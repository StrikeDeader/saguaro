// app/model_host/tests/host_stress_test.cpp - the model host's loop under a seeded random mix (hunt-loop-143):
// 1-16 chats of short and long prompts, follow-up turns, cancels at any moment, card memory refused for reads
// and steps (for a few steps, for a while, for ever), failed calls, parked chats and pictures waiting on the
// synthetic tower - all on the toy family, on CPU, on the host seat and on the device seat over gpu::fake.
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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sm = saguaro::model;
using namespace saguaro;

namespace {

uint64_t g_seed = 0;
int g_fail = 0;
uint64_t g_refuse_seeds = 0;    // seeds whose model-level refusal actually fired (a path-coverage signal)
uint64_t g_refusals = 0;        // model-level reads/steps refused across the run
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
    void release(void* p, int dev) override {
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

// The model-level "no room for this conversation" refusal: a read or a step comes back Status::wait with the
// refused row named - the shape the real engine takes when a card's VRAM is gone (host_loop_test's LanedModel,
// trimmed to the refusal).  It drives the loop's refusal paths (host_loop.cpp's read_ended and begin_group:
// give_card -> hold.clear, else hold.refused + hold), where the double-clear hang lived.  Everything else is
// delegated to the toy model; with `no_room` unset it behaves exactly as the toy model does.
struct RefusingModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    std::function<bool(uint64_t)> no_room;   // a conversation's id -> refuse its read and its step
    int refused_reads = 0, refused_steps = 0;
    explicit RefusingModel(std::unique_ptr<sm::Model> inner) : m(std::move(inner)) {}
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    sm::Status prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        if (no_room && no_room(row.conv)) {
            ++refused_reads;
            return sm::Status::wait("no VRAM for the rows (out of memory)");
        }
        return m->prefill(row, chunk, ctx);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& out) override { return m->decode(s, out); }
    sm::Status begin(int lane, const sm::Step& s, sm::StepOut& out) override {
        if (no_room) {
            for (int i = 0; i < (int) s.rows.size(); ++i)
                if (no_room(s.rows[(size_t) i].conv)) {
                    ++refused_steps;
                    out.refused = i;
                    return sm::Status::wait("no VRAM for the rows (out of memory)");
                }
        }
        return m->begin(lane, s, out);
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
        int chunk, int64_t stuck_ms, int64_t retry_ms, bool wait_on_shortfall, bool model_refuse,
        std::function<void(sched::HostConfig&)> set = {}) {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        cfg.pack = pack;
        spec = toy::describe(cfg);
        auto inner = toy::make(cfg);
        inner->bind({});
        if (model_refuse) refuse = std::make_unique<RefusingModel>(std::move(inner));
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
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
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
        if (set) set(hc);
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

    // step until idle or the budget runs out; false when the budget ran out first (a hang)
    bool drain(int max_steps, double seconds) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_steps; ++i) {
            if (loop->idle() && !store->io_pending()) return true;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
            if (!loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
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
    const int n_chats = ri(1, 16);
    const int rows = ri(1, 4);
    const int resident = ri(1, 4);
    const int keep = ri(1, 64);
    const int chunk = ri(7, 64);
    const int draft = ri(0, 3);
    const int64_t stuck_ms = ri(30, 130);
    const int64_t retry_ms = ri(2, 10);
    const bool wait_on_shortfall = pick(0.5);
    const bool has_pic = pick(0.25);
    const bool use_dir = pick(0.33);
    const bool model_refuse = pick(0.3);   // the model itself refuses reads/steps for card memory (Status::wait)

    const std::string pack = has_pic ? "toy-pic" : "toy";
    const std::string dir = use_dir
                                ? (std::filesystem::temp_directory_path() /
                                   ("host_stress_test-dir-" + std::to_string(seed))).string()
                                : "";
    if (use_dir) std::filesystem::remove_all(dir);

    Rig r(device, pack, rows, draft, resident, keep, dir, chunk, stuck_ms, retry_ms, wait_on_shortfall, model_refuse);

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
                      ("host_stress_test-" + std::to_string(seed) + "-" + std::to_string(i) + ".img1")).string();
            write_img1(c.blob, {solid(10, ri(1, 255))});
        } else {
            const int n = pick(2.0 / 3.0) ? ri(4, 40) : ri(200, 900);
            c.prompt = prompt_of((int) (seed * 1000 + i), n);
        }
        c.max_new = ri(1, 40);
        if (pick(0.2) && c.max_new > 2) {   // a stop token from the expected continuation: a "stop" end
            const auto g = toy::toy_greedy(c.prompt, (int) c.max_new);
            c.stop = g[ri(0, (int) g.size() - 1)];
        }
        c.submit_step = (int) ((int64_t) i * 800 / n_chats) + ri(0, 40);
        chats.push_back(std::move(c));
    }

    // the injections' moments
    const int phase_a = 800 + ri(0, 2200);
    const int refusal_kind = ri(0, 4);   // 0: none, 1: a window, 2: a longer window, 3: for ever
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
    if (model_refuse) {
        mr_on = ri(0, phase_a / 2);
        mr_off = pick(0.4) ? mr_on + ri(30, 600) : -1;
    }
    const int cancel_step = pick(0.8) ? ri(0, phase_a) : -1;
    const int cancel_slot = cancel_step >= 0 ? ri(0, n_chats - 1) : -1;
    const int read_fail_step = pick(0.5) ? ri(0, phase_a) : -1;
    const int bad_copy_step = pick(0.3) ? ri(0, phase_a) : -1;
    const bool decode_fail = pick(0.2);
    const bool tower_fail = has_pic && pick(0.15);

    if (decode_fail) toy::faults().fail_at = 1;
    if (tower_fail && r.tower) r.tower->fail_msg = "toy: the encode failed (stress)";
    if (has_pic && r.tower) r.tower->hold_ms = ri(0, 15);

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
        if (s == mr_on && r.refuse_model()) r.refuse_model()->no_room = [](uint64_t) { return true; };
        if (mr_off >= 0 && s == mr_off && r.refuse_model()) r.refuse_model()->no_room = nullptr;
        if (s == cancel_step && r.ev.open_idx(cancel_slot) >= 0) r.loop->cancel(cancel_slot);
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
        if (model_for_ever) r.refuse_model()->no_room = [](uint64_t) { return true; };
        if (r.tower) r.tower->gate_open = true;
        CHECK(r.drain(400000, 8.0));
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
    const int n0 = (int) r.ev.reqs.size();
    for (int i = 0; i < n0; ++i) {
        const Req& q = r.ev.reqs[i];
        if (q.ends != 1 || q.open) continue;
        if (q.finish != "length" && q.finish != "stop") continue;
        if (!pick(0.5)) continue;
        std::vector<int32_t> extra = prompt_of((int) (seed * 10 + i), ri(1, 20));
        std::vector<int32_t> p2 = cat(cat(q.prompt, q.toks), extra);
        if ((int64_t) p2.size() > toy::kContext - 2) continue;
        int64_t max_new2 = ri(1, 20);
        int32_t stop2 = -1;
        if (pick(0.2) && max_new2 > 2) {
            const auto g = toy::toy_greedy(p2, (int) max_new2);
            stop2 = g[ri(0, (int) g.size() - 1)];
        }
        r.submit(q.slot, p2, max_new2, stop2, q.pictures);
        followed = true;
    }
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
    bool at_rest = !r.store->io_pending();
    for (conv::Record* rec : r.store->records())
        at_rest = at_rest && !rec->busy && !rec->save && !rec->fetch;
    CHECK(at_rest);

    if (r.refuse_model()) {   // a path-coverage signal: the model-level refusal did fire for this seed
        const uint64_t n = (uint64_t) r.refuse_model()->refused_reads + (uint64_t) r.refuse_model()->refused_steps;
        g_refusals += n;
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