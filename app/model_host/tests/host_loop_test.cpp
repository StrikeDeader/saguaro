// app/model_host/tests/host_loop_test.cpp - the model host's loop on the toy family, on CPU: every case on the host
// seat and again on the device seat over gpu::fake (runtime/mem/src/part_memory_device.cpp + backend_cuda.cpp
// against src/gpu/fake/compat).
//
// The cases: greedy equals the reference; drafting changes no token and accepts some drafts; two rows decode in
// one step; a third request waits for a row; a cancel ends one row and not the other; a continuation reuses the
// whole history; an edited reply reuses the reply-start checkpoint; park + restore over the resident limit; a
// save to the session dir, a new store (a restart) and a continuation from the file; a seeded sampled request
// repeats; stop / length; a bad prompt fails alone; logprobs (host-logprobs-142): every written token's row -
// the known logits' own log-softmax, penalties over the cell's window, drafted tokens, the k's clamp, a stop
// token, and none at all when the request does not ask; the wire's sampling table's defaults as QFN's request
// path reads them (an absent top_p is 1.0, not the Params struct's 0.95; min_p clamps to 0..1; penalty_last_n
// caps at 4096).
#include "../host_plan.hpp"
#include "saguaro/conv/root.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/sched/watchdog.hpp"
#include "saguaro/serve/engine_server.hpp"
#include "toy_family.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>   // _getpid: the unique temp-file names (the CRT's own)
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>   // the temp names' getpid; the draft-line case's stderr capture (pipe / dup2) is
                      // POSIX-only and guarded below - the Windows build does not compile the tests
#define TEST_GETPID() ::getpid()
#endif

namespace sm = saguaro::model;
using namespace saguaro;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s [%s]\n", __FILE__, __LINE__, #c, g_seat); \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)
const char* g_seat = "";

struct Rec : sched::Events {
    struct S {
        std::vector<int32_t> toks;
        std::vector<saguaro::sample::LogprobRow> lps;   // host-logprobs-142: each written token's row, in write order
        std::string finish, mode, error;
        std::vector<int64_t> read;   // where each read call ended
        int64_t reused = -1, accepted = 0, offered = 0;
        bool waited = false, held = false;
    };
    std::map<int, S> s;
    void placed(int slot, const char* mode, const char*, int64_t) override { s[slot].mode = mode; }
    void queued(int slot, bool admitted) override {
        if (!admitted) s[slot].waited = true;
    }
    void waiting(int slot, const char*) override { s[slot].held = true; }
    std::vector<conv::Sent> moved;
    void sent(const conv::Sent& m) override { moved.push_back(m); }
    std::vector<int> reads;         // the slots' read calls and steps in order (a token: -1)
    void read_progress(int slot, int64_t pos, int64_t, double, int64_t) override {
        s[slot].read.push_back(pos);
        reads.push_back(slot);
    }
    void read_done(int slot, int64_t, int64_t reused, double, double) override { s[slot].reused = reused; }
    void token(int slot, int32_t tok) override {
        s[slot].toks.push_back(tok);
        reads.push_back(-1);
    }
    void token_lp(int slot, int32_t tok, const saguaro::sample::LogprobRow& lp) override {
        s[slot].lps.push_back(lp);
        token(slot, tok);   // (as the default does: the token still lands in toks and reads)
    }
    void done(int slot, int64_t, const char* finish, double, int64_t a, int64_t o) override {
        s[slot].finish = finish;
        s[slot].accepted = a;
        s[slot].offered = o;
    }
    void failed(int slot, const std::string& m) override { s[slot].error = m; }
    std::string lost_msg;
    void lost(const std::string& m) override { lost_msg = m; }
};

// The seat's memory with switches: `short_` refuses every allocation (a transient shortage), `bad_copies` fails
// that many of the next copies, `cap` bounds the card's bytes.
struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;
    int bad_copies = 0;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    size_t cap = SIZE_MAX, card = 0;
    std::map<void*, size_t> sizes;
    int alloc_budget = -1;   // >= 0: this many allocations pass, then every one refuses (until reset)
    void* alloc(int dev, size_t bytes) override {
        if (alloc_budget >= 0) {
            if (alloc_budget == 0) return nullptr;
            --alloc_budget;
        }
        if (short_ || (dev >= 0 && (bytes > cap || card > cap - bytes))) return nullptr;
        void* p = m->alloc(dev, bytes);
        if (p && dev >= 0) card += sizes[p] = bytes, most = std::max(most, card);
        return p;
    }
    std::function<bool()> waits;   // a graph under way on the card needs this thread: a free here would never return
    int hangs = 0, frees = 0;
    void release(void* p, int dev) override {
        if (dev >= 0) ++frees, hangs += waits && waits();
        if (auto it = sizes.find(p); it != sizes.end()) card -= it->second, sizes.erase(it);
        m->release(p, dev);
    }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override {
        if (bad_copies > 0) return --bad_copies, false;
        if (toy::faults().lost) return false;   // (a sticky device error: nothing answers)
        return m->copy(d, dd, s, sd, n);
    }
    bool device_backed() const override { return m->device_backed(); }
    size_t total = 0, most = 0;   // total: what mem_info says the card has; most: the highest use
    void mem_info(int dev, size_t* f, size_t* t) override {
        if (total) *t = total, *f = total > card ? total - card : 0;
        else m->mem_info(dev, f, t);
    }
    const char* name() const override { return m->name(); }
};

// The card's side played by the host reference; every third row is refused, so a step mixes both sides.
struct TestPicker final : saguaro::sample::WindowPicker {
    saguaro::sample::Sampler s;
    int reserved = 0, calls = 0, seen = 0;
    bool broken = false;
    void reserve(const float*, int, int, int) override { ++reserved; }
    bool pick(std::span<saguaro::sample::PickRow> rows, int vocab) override {
        ++calls;
        if (broken) return false;
        for (saguaro::sample::PickRow& r : rows) {
            if (++seen % 3 == 0 || !r.card_can()) continue;
            saguaro::sample::LogitsWindow w;
            w.rows = r.logits, w.n_rows = r.n, w.vocab = vocab;
            s.verify(w, nullptr, 0, std::span<const int32_t>(r.drafts, (size_t) (r.n - 1)), r.p, r.hist, r.hist_len, r.out);
            r.done = true;
        }
        return true;
    }
};

// A model of several stages, played on the toy: a step begun is worked only at its finish(), so its rows, tokens and
// window have to stand until then.  Steps land in order; `slow` ones only after some questions.
struct LanedModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    int n;
    bool slow = false;
    int step_asks = 0;
    struct Under { const sm::SeqView* rows; const int32_t* tokens; sm::StepShape shape; sm::StepOut* out; std::vector<uint64_t> convs; };
    std::map<int, Under> under;
    std::deque<int> order;
    sm::StepShape largest{0, 0};
    int most = 0, finished = 0, fail_at = -1, wrong = 0;
    bool refuse_lost = false;               // ... and its state is unknown
    int refuse_at = -1, refused_rows = 0;   // from this begin() on the first step of several rows finds no memory for its last one
    std::atomic<bool> gate_begin{false}, gate_begin_open{false}, begin_entered{false};
    int begin_calls = 0;
    // a read under way: worked only at its read_finish(), so what it was given has to stand; it lands after `asks` questions
    bool beside = false, reading = false;
    int lands = 0;
    bool down = false;   // land(): what is under way needs the host's thread no more
    bool waits() const { return !down && (!under.empty() || reading); }
    bool land() override { return ++lands, down = true; }
    int asks = 0, asked = 0, reads = 0, fail_read = -1, steps_beside = 0;
    int64_t longest = 0;
    const sm::SeqView* read_row = nullptr;
    std::span<const int32_t> read_chunk_;
    sm::ReadCtx* read_ctx = nullptr;
    bool reads_beside() const override { return beside; }
    bool yields = false;
    bool reads_yield() const override { return yields; }
    int64_t short_most = 0;
    int64_t short_read() const override { return short_most; }
    // no memory for a chat's read or step while `no_room` says so; several reads in one call, the refused ones left out
    std::function<bool(const sm::SeqView&)> no_room;
    inline static int next_together = 1;   // (the loop asks once, at its start)
    int together = next_together, refused_reads = 0, shared_reads = 0;
    std::span<ReadPart> parts;
    int reads_together() const override { return together; }
    sm::Status refused(const sm::SeqView& r) {
        return no_room && no_room(r) ? (++refused_reads, sm::Status::wait("no VRAM for the rows (out of memory)")) : sm::Status{};
    }
    sm::Status read_begin(std::span<ReadPart> ps) override {
        wrong += reading;
        size_t in = 0;
        for (ReadPart& p : ps) wrong += busy(p.row.conv), p.st = refused(p.row), in += p.st.ok;
        if (in == 0) return ps[0].st;
        reading = true, down = false, parts = ps, over.clear(), asked = 0, ++shared_reads;
        return {};
    }
    sm::Status read_begin(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        wrong += reading || busy(r.conv) || x.decode_share <= 0;
        if (sm::Status s = refused(r); !s.ok) return s;
        reading = true, down = false, read_row = &r, read_chunk_ = c, read_ctx = &x, asked = 0;
        longest = std::max(longest, (int64_t) c.size());
        return {};
    }
    // the watchdog's cases: a step or a read that does not land until *stand
    const std::atomic<bool>* stand = nullptr;
    int stand_step = -1;
    bool stand_read = false;
    bool stands(bool here) const { return here && stand && !stand->load(); }
    bool read_landed() override { return wrong += !reading, ++asked > asks && !stands(stand_read); }
    sm::Status read_finish() override {
        wrong += !reading;
        reading = false;
        if (++reads == fail_read) return sm::Status::fail("this read fails");
        if (!parts.empty()) {
            for (ReadPart& p : std::exchange(parts, {}))
                if (p.st.ok && !over.count(&p)) p.st = m->prefill(p.row, p.chunk, *p.ctx);
            return {};
        }
        return m->prefill(*read_row, read_chunk_, *read_ctx);
    }
    int early = 0;                      // so many parts of a shared read are through one after the other, 20 questions apart
    std::set<const ReadPart*> over;
    bool read_part_over(ReadPart& p) override {
        wrong += !reading || &p < parts.data() || &p >= parts.data() + parts.size();
        if (over.count(&p)) return true;
        if (!p.st.ok || (int) over.size() >= early || asked < 20 * (int) (over.size() + 1)) return false;
        over.insert(&p);
        p.st = m->prefill(p.row, p.chunk, *p.ctx);
        return true;
    }
    // `behind`: what a step leaves in the fixed parts stands there only after settle(), or at the chat's next call
    bool behind = false;
    int settled_late = 0;
    struct Late { void* at; std::vector<uint8_t> bytes; };
    std::map<uint64_t, std::vector<Late>> late;
    void hold_back(const sm::SeqView& r) {
        std::vector<Late>& v = late[r.conv];
        for (const size_t i : {(size_t) 1, (size_t) 2}) {   // ("acc", "win")
            const sm::PartRegion& p = r.kv.parts[i].vram.base ? r.kv.parts[i].vram : r.kv.parts[i].host;
            v.push_back({p.base, {(const uint8_t*) p.base, (const uint8_t*) p.base + p.bytes}});
            std::memset(p.base, 0xA5, p.bytes);
        }
    }
    void settle(uint64_t conv) override {
        const auto it = late.find(conv);
        if (it == late.end()) return;
        for (const Late& x : it->second) std::memcpy(x.at, x.bytes.data(), x.bytes.size());
        late.erase(it), ++settled_late;
    }
    LanedModel(std::unique_ptr<sm::Model> inner, int lanes) : m(std::move(inner)), n(lanes) {}
    bool busy(uint64_t conv) const {
        for (const auto& [l, u] : under)
            if (std::find(u.convs.begin(), u.convs.end(), conv) != u.convs.end()) return true;
        return false;
    }
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    // a lone call in pieces, every card's copy on a thread of its own; at `cut` card 1 has not made its copy yet
    int piece = 0, cut = 0;
    bool cut_fails = false;
    sm::Status pieces(sm::SeqView r, std::span<const int32_t> c, sm::ReadCtx& x) {
        for (int64_t at = 0, n = (int64_t) c.size(); at < n;) {
            const int64_t k = std::min<int64_t>(piece, n - at);
            sm::ReadCtx y = x;
            if (at + k < n) y.logits = nullptr;
            if (sm::Status s = m->prefill(r, c.subspan((size_t) at, (size_t) k), y); !s.ok) return s;
            at += k, r.pos += k;
            const bool now = cut > 0 && at >= cut;
            const sm::PartRegion& h = r.kv.parts[3].host;
            std::thread a([&] { x.card_at(0, at, {}); }), b([&] { if (!now) x.card_at(1, at, {}); });
            x.card_at(-1, at, {(const uint8_t*) h.base, h.bytes});
            a.join(), b.join();
            if (!now) continue;
            cut = 0;
            if (cut_fails) return sm::Status::fail("this read fails");
            sm::Status s;
            s.stopped = true, s.done = at;
            return s;
        }
        return {};
    }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        wrong += busy(r.conv) || reading;
        if (sm::Status s = refused(r); !s.ok) return s;
        settle(r.conv);
        if (piece > 0 && x.card_at) return pieces(r, c, x);
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return ++wrong, m->decode(s, o); }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    int lanes() const override { return n; }
    sm::Status reserve(const sm::StepShape& s) override { return largest = s, sm::Status{}; }
    sm::Status begin(int lane, const sm::Step& s, sm::StepOut& o) override {
        if (++begin_calls == 1 && gate_begin.load()) {
            begin_entered.store(true);
            for (int i = 0; i < 5000 && !gate_begin_open.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (refuse_at >= 0 && begin_calls >= refuse_at && refused_rows == 0 && s.shape.rows > 1) {
            ++refused_rows, o.refused = s.shape.rows - 1, o.lost = refuse_lost;
            return sm::Status::fail("no VRAM is left on card 0 for the conversation's window (out of memory)");
        }
        for (int i = 0; i < s.shape.rows; ++i)
            if (sm::Status st = refused(s.rows[(size_t) i]); !st.ok) return o.refused = i, st;
        wrong += lane < 0 || lane >= n || under.count(lane) || s.shape.rows > largest.rows || s.shape.width > largest.width;
        Under u{s.rows.data(), s.tokens.data(), s.shape, &o, {}};
        for (const sm::SeqView& r : s.rows) wrong += busy(r.conv) || (reading && parts.empty() && read_row->conv == r.conv), u.convs.push_back(r.conv);
        steps_beside += reading;
        under[lane] = u, down = false;
        order.push_back(lane);
        most = std::max(most, (int) under.size());
        return {};
    }
    bool landed(int lane) override { return wrong += !under.count(lane), !slow || ++step_asks % 4 == 0; }
    sm::Status finish(int lane) override {
        while (stands(finished + 1 == stand_step)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (order.empty() || order.front() != lane) return ++wrong, sm::Status::fail("a step finished out of order");
        const Under u = under[lane];
        under.erase(lane);
        order.pop_front();
        if (++finished == fail_at) return sm::Status::fail("this step fails");
        sm::HandleSet hs;
        for (int i = 0; i < u.shape.rows; ++i) settle(u.rows[i].conv);
        const sm::Status s = m->decode({{u.rows, (size_t) u.shape.rows}, {u.tokens, (size_t) (u.shape.rows * u.shape.width)}, u.shape, {}, hs}, *u.out);
        for (int i = 0; behind && s.ok && i < u.shape.rows; ++i) hold_back(u.rows[i]);
        return s;
    }
};

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sm::Model> model;
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    Rig(bool device, int rows, int draft, int resident = 4, int keep = 64, std::string dir = "", int chunk = 7,
        int32_t turn = -1, int64_t max_cells = toy::kContext, saguaro::sample::WindowPicker* picker = nullptr,
        int64_t root_min = 2048, std::function<void(conv::StoreConfig&, sched::HostConfig&)> set = {}, int lanes = 1,
        int group_min = 1) {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        spec = toy::describe(cfg);
        model = toy::make(cfg);
        if (lanes > 1) model = std::make_unique<LanedModel>(std::move(model), lanes);
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;   // small: the conversations grow
        sc.max_cells = max_cells;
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
        hc.turn_token = turn;
        hc.root_min = root_min;
        hc.head_dev = mem->device_backed() ? 0 : -1;
        hc.picker = picker;
        hc.group_min = group_min;
        hc.check_picks = picker != nullptr;
        hc.stuck_ms = 60, hc.retry_ms = 5;
        if (set) set(sc, hc);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
        loop = std::make_unique<sched::HostLoop>(*model, spec, *store, *mem, hc, ev);
    }
    void submit(int slot, std::vector<int32_t> prompt, int max_new, int32_t stop = -1, double temp = 0, uint64_t seed = 0,
                int lp_top = -1, int last_n = 0, float rep = 1.0f, float freq = 0.0f, float pres = 0.0f,
                int64_t root_doc = -1) {
        sched::Submit s;
        s.slot = slot;
        s.prompt = std::move(prompt);
        s.max_new = max_new;
        s.params.greedy = temp <= 0;
        s.params.temperature = (float) temp;
        s.params.seed = seed;
        s.lp_top = lp_top;   // host-logprobs-142: the request's logprobs=<n> (-1: it asked none)
        s.params.penalty_last_n = last_n;
        s.params.penalty_repeat = rep;
        s.params.penalty_freq = freq;
        s.params.penalty_present = pres;
        s.root_doc = root_doc;
        if (stop >= 0) s.stop = {stop};
        loop->submit(std::move(s));
    }
    void run(int max_steps = 100000) {
        for (int i = 0; i < max_steps && !loop->idle(); ++i)
            if (!loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));   // (a file, or memory)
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

// A read beside a decoding row: at least 512 tokens a call however slow, one reading row a turn, decode steps between;
// the whole chunk when nothing decodes.
void beside_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), beside" : "host seat, beside";
    using V = std::vector<int64_t>;
    {
        Rig r(device, 3, 0, 4, 64, "", 800);
        r.submit(0, prompt_of(3, 900), 4);
        r.run();
        CHECK((r.ev.s[0].read == V{800, 899, 900}));   // (a call ends at the reply-start checkpoint)
    }
    for (const double starve : {20.0, 0.0}) {   // the read with the least left first; every one starved: in turns
        Rig r(device, 3, 0, 4, 64, "", 800, -1, toy::kContext, nullptr, 2048,
              [=](conv::StoreConfig&, sched::HostConfig& hc) { hc.beside_ms = 0, hc.read_starve_s = starve; });
        r.submit(0, prompt_of(4, 20), 400);
        for (int i = 0; i < 4; ++i) r.loop->step();
        CHECK(r.ev.s[0].toks.size() >= 2);
        r.ev.reads.clear();
        r.submit(1, prompt_of(5, 980), 3);
        while (r.ev.s[1].read.empty() && r.ev.s[1].error.empty()) r.loop->step();
        r.submit(2, prompt_of(6, 300), 3);
        r.run();
        CHECK(r.ev.s[1].read.size() == 3 && r.ev.s[2].read.size() == 2 && r.ev.s[1].read[0] == 512);
        std::vector<int> order;
        for (size_t i = 0; i < r.ev.reads.size(); ++i) {
            if (r.ev.reads[i] < 0) continue;
            CHECK(i == 0 || r.ev.reads[i - 1] < 0);   // never two calls in a row
            order.push_back(r.ev.reads[i]);
        }
        CHECK(order == (starve > 0 ? std::vector<int>{1, 2, 2, 1, 1} : std::vector<int>{1, 1, 2, 1, 2}));
        CHECK(r.ev.s[0].toks.size() == 400);
    }
    for (const double share : {0.0, 1e9}) {   // one step a call, or the share of its time first (here: the whole answer)
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [=](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = share; });
        r.submit(0, prompt_of(1, 5), 60);
        while (r.ev.s[0].toks.empty()) r.loop->step();
        r.submit(1, prompt_of(2, 140), 4);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        CHECK(share > 0 ? r.ev.s[1].read.size() == 1 : r.ev.s[1].read.size() >= 20);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(prompt_of(1, 5), 60) && r.ev.s[1].toks == toy::toy_greedy(prompt_of(2, 140), 4));
    }
}

// A read under way beside the steps (Model::read_begin): the answers go on through it and every token is as alone.
void beside_read_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a read beside steps" : "host seat, a read beside steps";
    const auto p1 = prompt_of(1, 5), p2 = prompt_of(2, 140), p3 = prompt_of(3, 90);
    auto rig = [&](int lanes, int asks) {
        auto r = std::make_unique<Rig>(device, 4, 3, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048,
                                       [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, lanes);
        LanedModel& m = static_cast<LanedModel&>(*r->model);
        m.beside = true, m.asks = asks;
        return r;
    };
    auto of = [](Rig& r) -> LanedModel& { return static_cast<LanedModel&>(*r.model); };
    for (const int lanes : {2, 3})
        for (const int asks : {0, 5}) {
            auto r = rig(lanes, asks);
            r->submit(0, p1, 200);
            while (r->ev.s[0].toks.empty()) r->loop->step();
            r->submit(1, p2, 30);
            r->submit(2, p3, 30, -1, 0.9, 7);
            r->run();
            Rig one(device, 1, 0);
            one.submit(0, p3, 30, -1, 0.9, 7);
            one.run();
            CHECK(r->ev.s[0].toks == toy::toy_greedy(p1, 200) && r->ev.s[1].toks == toy::toy_greedy(p2, 30));
            CHECK(r->ev.s[2].toks == one.ev.s[0].toks);
            CHECK(of(*r).wrong == 0 && of(*r).reads >= 7 && of(*r).longest == 40 && of(*r).steps_beside >= of(*r).reads * asks / 2);
        }
    {   // the answer ends first: the read lands by itself; then a stop in a read, which ends at the call's end
        auto r = rig(2, 30);
        r->submit(0, p1, 3);
        while (r->ev.s[0].toks.empty()) r->loop->step();
        r->submit(1, p2, 8);
        r->run();
        CHECK(r->ev.s[1].toks == toy::toy_greedy(p2, 8) && of(*r).wrong == 0);
        r->submit(2, p1, 60);
        while (r->ev.s[2].toks.empty()) r->loop->step();
        r->submit(3, p3, 8);
        while (!of(*r).reading) r->loop->step();
        r->loop->cancel(3);
        r->loop->step();
        CHECK(r->ev.s[3].finish.empty());
        r->run();
        CHECK(r->ev.s[3].finish == "cancel" && r->ev.s[3].toks.empty() && r->ev.s[2].toks == toy::toy_greedy(p1, 60));
        r->submit(4, p3, 8);   // its conversation holds what was read
        r->run();
        CHECK(r->ev.s[4].reused >= 40 && r->ev.s[4].toks == toy::toy_greedy(p3, 8) && of(*r).wrong == 0);
    }
    {   // a read that fails ends its own request only; a loop that goes away ends its read
        auto r = rig(2, 2);
        of(*r).fail_read = 2;
        r->submit(0, p1, 80);
        while (r->ev.s[0].toks.empty()) r->loop->step();
        r->submit(1, p2, 8);
        r->run();
        CHECK(r->ev.s[1].finish == "error" && r->ev.s[0].toks == toy::toy_greedy(p1, 80) && of(*r).wrong == 0);
        r->submit(2, p1, 80);
        while (r->ev.s[2].toks.empty()) r->loop->step();
        r->submit(3, p3, 8);
        while (!of(*r).reading) r->loop->step();
        r->loop.reset();
        CHECK(!of(*r).reading);
    }
}

std::string temp_dir(const char* what, bool device) {
    const auto d = std::filesystem::temp_directory_path() /
                   (std::string("host_loop_test-") + what + "-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"));
    std::filesystem::remove_all(d);
    return d.string();
}

// The card too small for what runs: the chats wait for each other, every answer comes out whole.
void memory_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), memory" : "host seat, memory";
    const auto p1 = prompt_of(31, 20), p2 = prompt_of(32, 24), p3 = prompt_of(33, 22);
    size_t one = 0, window = 0;   // the card bytes of one grown chat, and of the loop alone
    {
        Rig r(device, 3, 3);
        window = r.mem->card;
        r.submit(0, p1, 300);
        r.run();
        one = r.mem->card - window;
        CHECK(r.loop->stats().held == 0);
    }
    // room for one grown chat and a little: two, then three that all want to grow; also with steps under way at once
    for (const int how : {0, 1, 2, 3}) {
        for (const int n : {2, 3}) {
            const int draft = how & 1 ? 3 : 0, lanes = how & 2 ? 2 : 1;
            Rig r(device, 3, draft, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; }, lanes);
            if (lanes > 1) static_cast<LanedModel&>(*r.model).slow = static_cast<LanedModel&>(*r.model).behind = true;
            r.mem->cap = r.mem->card + one + one / 2;
            const std::vector<int32_t> p[3] = {p1, p2, p3};
            for (int s = 0; s < n; ++s) r.submit(s, p[s], 300);
            r.run();
            for (int s = 0; s < n; ++s)
                CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].error.empty() && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
            CHECK(r.loop->stats().held > 0 && r.loop->stats().paused > 0 && r.loop->stats().memory_ends == 0);
            CHECK(r.ev.s[n - 1].held);
            if (lanes > 1) CHECK(static_cast<LanedModel&>(*r.model).wrong == 0 && static_cast<LanedModel&>(*r.model).most == 2 &&
                                 static_cast<LanedModel&>(*r.model).settled_late > 0);
        }
    }
    for (const int n : {2, 3}) {   // the model finds no room for any step (no chat's cells move): the newest pauses, and what its last step left goes with it
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.behind = true;
        const std::vector<int32_t> p[3] = {p1, p2, p3};
        for (int s = 0; s < n; ++s) r.submit(s, p[s], 300);
        const auto out = [&] { bool all = true; for (int s = 0; s < n; ++s) all &= r.ev.s[s].toks.size() >= 40; return all; };
        for (int i = 0; i < 4000 && !out(); ++i) r.loop->step();
        m.no_room = [&](const sm::SeqView&) { return r.loop->stats().paused == 0; };
        r.run();
        for (int s = 0; s < n; ++s) CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].error.empty() && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
        CHECK(r.loop->stats().paused > 0 && r.loop->stats().memory_ends == 0 && m.wrong == 0);
    }
    {   // a new chat finds no room beside a running one: it waits for it, never an error
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; });
        r.submit(0, p1, 300);
        for (int i = 0; i < 100; ++i) r.loop->step();
        r.mem->cap = r.mem->card;
        r.submit(1, p2, 5);
        for (int i = 0; i < 20; ++i) r.loop->step();
        CHECK(r.ev.s[1].held && r.ev.s[1].toks.empty() && r.ev.s[1].finish.empty());
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 5));
    }
    {   // alone and nothing can give: the answer ends with what it has, its conversation goes on later
        Rig r(device, 2, 3);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        const auto t0 = std::chrono::steady_clock::now();
        r.run();
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(50));   // (stuck_ms 60, from its first wait)
        const auto got = r.ev.s[0].toks, ref = toy::toy_greedy(p1, 300);
        CHECK(r.ev.s[0].finish == "memory" && r.ev.s[0].error.empty() && got.size() >= 40 && got.size() < 300);
        CHECK(std::equal(got.begin(), got.end(), ref.begin()) && r.loop->stats().memory_ends == 1);
        r.mem->cap = SIZE_MAX;
        const auto next = cat(cat(p1, got), prompt_of(34, 3));
        r.submit(1, next, 10);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) (p1.size() + got.size()) - 1 && r.ev.s[1].toks == toy::toy_greedy(next, 10));
    }
    {   // the card runs full though the allocations would pass: they stop at the floor, the chats take turns
        const size_t floor = one / 4;
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [=](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.stuck_ms = 20000;
            sc.card_floor = floor;
        });
        r.mem->total = r.mem->card + one + one / 2 + floor;
        r.submit(0, p1, 300);
        r.submit(1, p2, 300);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 300));
        CHECK(r.loop->stats().held > 0 && r.mem->most + floor <= r.mem->total);
    }
    {   // cancelled while it waits
        Rig r(device, 2, 0);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        while (!r.ev.s[0].held) r.loop->step();
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle());
    }
}

// SAGUARO_HOST_WAIT_ON_SHORTFALL: past the floor a chat holds its row and retries, past the old stuck_ms too;
// only length at max_context, a cancel, or a need that is not a memory shortage (a prompt past the context)
// ends it.  The Rig's stuck_ms is 60 ms, so every capped wait below runs longer than it: without the switch
// these answers end "memory" and the checks fail.
void wait_shortfall_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), wait on shortfall" : "host seat, wait on shortfall";
    const auto p1 = prompt_of(31, 20), p2 = prompt_of(32, 24), p3 = prompt_of(33, 22);
    auto set = [](conv::StoreConfig&, sched::HostConfig& hc) { hc.wait_on_shortfall = true; };
    auto drive = [](Rig& r, int ms) {   // step, sleeping, for about ms - past stuck_ms (60) and retry_ms (5)
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms)
            r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    auto until_held = [&](Rig& r, int slot) {
        for (int i = 0; i < 2000 && !r.ev.s[slot].held; ++i)
            r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(r.ev.s[slot].held);
    };
    {   // waits, gets room, goes on: a new chat holds beside a running one, past stuck_ms, then both finish
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        for (int i = 0; i < 100; ++i) r.loop->step();
        r.mem->cap = r.mem->card;
        r.submit(1, p2, 5);
        until_held(r, 1);
        drive(r, 120);
        CHECK(r.ev.s[1].held && r.ev.s[1].toks.empty() && r.ev.s[1].finish.empty() && r.ev.s[1].error.empty());
        CHECK(r.loop->stats().memory_ends == 0);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 5));
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[1].finish == "length" && r.loop->stats().memory_ends == 0);
    }
    {   // never gets room: alone, capped, it still waits after stuck_ms - no "memory" end, no idle loop
        Rig r(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        until_held(r, 0);
        drive(r, 150);
        CHECK(r.ev.s[0].finish.empty() && r.ev.s[0].error.empty() && r.ev.s[0].held && !r.loop->idle());
        CHECK(r.loop->stats().memory_ends == 0);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].toks == toy::toy_greedy(p1, 300) &&
              r.loop->stats().memory_ends == 0);
    }
    {   // cancelled while waiting: the cancel, not the shortfall, ends it
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        until_held(r, 0);
        drive(r, 80);
        CHECK(r.ev.s[0].finish.empty());
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle() && r.loop->stats().memory_ends == 0);
    }
    {   // two (three) chats waiting: the card refuses every allocation, so pausing one frees nothing
        // usable - all hold, past stuck_ms, and all go on whole once it answers again
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        const std::vector<int32_t> p[3] = {p1, p2, p3};
        for (int s = 0; s < 3; ++s) r.submit(s, p[s], 300);
        for (int i = 0; i < 2000 && (r.ev.s[0].toks.size() < 40 || r.ev.s[1].toks.size() < 40 || r.ev.s[2].toks.size() < 40); ++i)
            r.loop->step();
        r.mem->short_ = true;
        for (int s = 0; s < 3; ++s) until_held(r, s);
        drive(r, 120);
        for (int s = 0; s < 3; ++s) CHECK(r.ev.s[s].finish.empty() && r.ev.s[s].error.empty() && r.ev.s[s].held);
        CHECK(r.loop->stats().memory_ends == 0 && r.loop->stats().paused > 0);
        r.mem->short_ = false;
        r.run();
        for (int s = 0; s < 3; ++s)
            CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
        CHECK(r.loop->stats().memory_ends == 0);
    }
    {   // nothing can ever make room: a prompt past max_cells is refused at admission, never held, never waited
        Rig r(device, 1, 0, 4, 64, "", 7, -1, /*max_cells=*/32, nullptr, 2048, set);
        r.submit(0, prompt_of(51, 32), 5);
        r.run();
        CHECK(r.ev.s[0].finish == "error" && !r.ev.s[0].error.empty() && !r.ev.s[0].held && r.loop->idle());
    }
}

// The model finds no memory for a read or a step before anything of it runs: that chat waits, keeps its conversation and
// goes on when there is room; the others of a shared read are read.
void refused_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), refused" : "host seat, refused";
    const auto p0 = prompt_of(70, 60);
    for (const bool shared : {false, true})
        for (const bool beside : {false, true}) {
            LanedModel::next_together = shared ? 4 : 1;
            Rig r(device, 4, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 5000, hc.decode_share = 1; }, 2);
            LanedModel::next_together = 1;
            LanedModel& m = static_cast<LanedModel&>(*r.model);
            m.beside = beside || shared;
            r.submit(0, p0, 8);
            r.run();
            const auto next = cat(cat(p0, toy::toy_greedy(p0, 8)), prompt_of(71, 30));   // a second turn: the state to lose
            uint64_t conv = r.store->records().at(0)->id;
            bool full = true;
            m.no_room = [&](const sm::SeqView& v) { return full && v.conv == conv; };
            if (beside) {
                r.submit(3, prompt_of(74, 12), 400);
                while (r.ev.s[3].toks.empty()) r.loop->step();
            }
            r.ev.s[0] = {};
            r.submit(0, next, 6);
            r.submit(1, prompt_of(72, 50), 6);
            r.submit(2, prompt_of(73, 45), 6);
            for (int i = 0; i < 20000 && (r.ev.s[1].finish.empty() || r.ev.s[2].finish.empty()); ++i)
                if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
            for (int i = 1; i < 3; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(71 + i, i == 1 ? 50 : 45), 6));
            CHECK(r.ev.s[0].held && r.ev.s[0].finish != "error" && m.refused_reads > 0 && (m.shared_reads > 0) == shared);
            full = false;
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.ev.s[0].reused == (int64_t) p0.size() + 7 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
            CHECK(m.wrong == 0 && r.loop->stats().memory_ends == 0);
        }
    {   // a step's row that is refused: the others step meanwhile
        Rig r(device, 3, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 5000; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        for (int i = 0; i < 3; ++i) r.submit(i, prompt_of(80 + i, 12), 60);
        while (r.ev.s[2].toks.size() < 10) r.loop->step();
        bool full = true;
        uint64_t conv = r.store->records().at(1)->id;
        m.no_room = [&](const sm::SeqView& v) { return full && v.conv == conv; };
        int ended = 0;
        for (int i = 0; i < 20000 && ended < 2; ++i) {
            r.loop->step();
            ended = 0;
            for (int s = 0; s < 3; ++s) ended += !r.ev.s[s].finish.empty();
        }
        full = false;
        r.run();
        for (int i = 0; i < 3; ++i) CHECK(r.ev.s[i].error.empty() && r.ev.s[i].toks == toy::toy_greedy(prompt_of(80 + i, 12), 60));
        CHECK(ended == 2 && m.refused_reads > 0 && m.wrong == 0 && r.loop->stats().memory_ends == 0);
    }
    for (int k = 0; k < 6; ++k) {   // never any room for several that are tried in one call: they do not wait for each other for ever
        const int chats = 2 + k / 2;
        const bool steps = k % 2;
        LanedModel::next_together = 4;
        Rig r(device, chats, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig& sc, sched::HostConfig& hc) { hc.decode_share = 1, sc.keep_bytes = 0; }, 2, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true;
        if (!steps) m.no_room = [](const sm::SeqView&) { return true; };
        for (int i = 0; i < chats; ++i) r.submit(i, prompt_of(90 + i, 40), 60);
        if (steps) {
            while (r.ev.s[0].toks.size() < 5 || r.ev.s[chats - 1].toks.size() < 5) r.loop->step();
            m.no_room = [](const sm::SeqView&) { return true; };
        }
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);   // (stuck_ms is 60)
        while (!r.loop->idle() && std::chrono::steady_clock::now() < until)
            if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(r.loop->idle() && m.refused_reads > 0 && r.loop->stats().memory_ends == (uint64_t) chats);
        m.no_room = {};
        r.run();
    }
    {   // short prompts read in one call: each answers once its own tokens are through, and one that is cancelled then leaves the others alone
        LanedModel::next_together = 4;
        Rig r(device, 4, 0, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048, [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true, m.early = 2, m.asks = 400, m.short_most = 32;   // (no stop for the checkpoint: one call)
        for (int i = 0; i < 4; ++i) r.submit(i, prompt_of(110 + i, 20), 30);
        while (r.ev.s[1].toks.size() < 5) r.loop->step();
        CHECK(m.reading && m.shared_reads == 1 && !r.ev.s[0].toks.empty() && r.ev.s[2].toks.empty() && r.ev.s[3].toks.empty());
        r.loop->cancel(0);
        while (r.ev.s[0].finish.empty() && m.reading) r.loop->step();
        CHECK(m.reading && !r.ev.s[0].finish.empty());
        r.run();
        for (int i = 1; i < 4; ++i) CHECK(r.ev.s[i].error.empty() && r.ev.s[i].toks == toy::toy_greedy(prompt_of(110 + i, 20), 30));
        CHECK(m.wrong == 0 && m.steps_beside > 0);
    }
    for (const bool lost : {false, true}) {   // refused for good before anything ran: the chat ends, its conversation stays unless its state is unknown
        Rig r(device, 4, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        for (int i = 0; i < 4; ++i) r.submit(i, prompt_of(94 + i, 20), 30);
        while (r.ev.s[3].toks.size() < 5) r.loop->step();
        m.refuse_lost = lost, m.refuse_at = m.begin_calls + 1;
        r.run();
        int ended = 0;
        for (int i = 0; i < 4; ++i) {
            ended += !r.ev.s[i].error.empty();
            CHECK(!r.ev.s[i].error.empty() || r.ev.s[i].toks == toy::toy_greedy(prompt_of(94 + i, 20), 30));
        }
        CHECK(ended == 1 && m.refused_rows == 1 && r.store->records().size() == (lost ? 3u : 4u));
    }
    for (const bool steps : {false, true}) {   // no room while idle chats sit on the card: the longest idle ones leave it, one a refusal, and nobody waits
        Rig r(device, 1, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        std::vector<conv::Record*> idle;
        for (int i = 0; i < 5; ++i) {
            r.ev.s[0] = {};
            r.submit(0, prompt_of(60 + i, 30), 6);
            r.run();
            idle.push_back(r.store->records().back());
        }
        idle[1]->root = true;   // (a shared opening is not an idle chat)
        const auto on_card = [&] {
            int n = 0;
            for (const conv::Record* x : idle) n += x->tier == conv::Tier::device;
            return n;
        };
        CHECK(on_card() == 5);
        if (!steps) m.no_room = [&](const sm::SeqView&) { return on_card() > 3; };
        r.ev.s[0] = {};
        r.submit(0, prompt_of(69, 30), 40);
        while (r.ev.s[0].toks.size() < 5 && !r.loop->idle()) r.loop->step();
        if (steps) m.no_room = [&](const sm::SeqView&) { return on_card() > 3; };
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt_of(69, 30), 40));
        CHECK(m.refused_reads == 2 && r.loop->stats().held == 0 && r.loop->stats().memory_ends == 0 && m.wrong == 0);
        CHECK(idle[0]->tier == conv::Tier::host && idle[1]->tier == conv::Tier::device && idle[2]->tier == conv::Tier::host && on_card() == 3);
        m.no_room = {}, idle[1]->root = false;
        r.ev.s[0] = {};
        r.submit(0, cat(cat(prompt_of(60, 30), toy::toy_greedy(prompt_of(60, 30), 6)), prompt_of(68, 9)), 6);
        r.run();
        CHECK(r.ev.s[0].reused >= 30 && r.ev.s[0].toks == toy::toy_greedy(cat(cat(prompt_of(60, 30), toy::toy_greedy(prompt_of(60, 30), 6)), prompt_of(68, 9)), 6));
    }
    {   // never any room, alone: it ends with the reason after stuck_ms, its conversation kept
        Rig r(device, 1, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        r.submit(0, p0, 8);
        r.run();
        m.no_room = [](const sm::SeqView&) { return true; };
        const auto next = cat(cat(p0, toy::toy_greedy(p0, 8)), prompt_of(71, 30));
        r.ev.s[0] = {};
        r.submit(0, next, 6);
        r.run();
        CHECK(r.ev.s[0].error.find("out of memory") != std::string::npos && r.loop->stats().memory_ends == 1 && r.loop->stats().held == 1);
        m.no_room = {};
        r.ev.s[0] = {};
        r.submit(0, next, 6);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) p0.size() + 7 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
    }
}

// A chat at rest gives its card memory back after idle_give_s, never earlier, and goes on from its RAM copy.
void rest_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), rest" : "host seat, rest";
    using namespace std::chrono;
    const auto p1 = prompt_of(61, 60), p2 = prompt_of(62, 30);
    for (const double give : {300.0, 0.0}) {
        auto now = steady_clock::now();
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            sc.clock = [&now] { return now; };
            hc.idle_give_s = give;
        });
        const auto on_card = [&] {
            int n = 0;
            for (const conv::Record* x : r.store->records()) n += x->tier == conv::Tier::device;
            return n;
        };
        r.submit(0, p1, 8);
        r.run();
        now += seconds(200);
        r.submit(0, p2, 8);
        r.run();
        CHECK(!r.loop->step() && on_card() == 2);
        now += seconds(99);   // 299 s and 99 s
        CHECK(!r.loop->step() && on_card() == 2);
        now += seconds(1);
        CHECK(r.loop->step() == (give > 0) && on_card() == (give > 0 ? 1 : 2) && r.store->stats().parks == (give > 0 ? 1u : 0u));
        CHECK(!r.loop->step());
        now += seconds(200);
        CHECK(r.loop->step() == (give > 0) && on_card() == (give > 0 ? 0 : 2));
        const auto next = cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(63, 4));
        r.submit(1, next, 6);   // its next turn: from the RAM copy, nothing read again
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) next.size() - 5 && r.ev.s[1].toks == toy::toy_greedy(next, 6));
        CHECK(r.store->stats().restores == (give > 0 ? 1u : 0u));
        if (give > 0) {   // the loop's own thread wakes for it, and its quiet point follows (the experts take the room)
            std::atomic<int> at{0};
            Rig q(device, 1, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
                hc.idle_give_s = 0.05;
                hc.on_quiet = [&at] { ++at; };
            });
            std::thread t([&] { q.loop->run(); });
            q.submit(0, p1, 5);
            for (int i = 0; i < 20000 && at < 2; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            q.loop->quit();
            t.join();
            CHECK(at == 2 && q.store->stats().parks == 1);
        }
    }
    {   // the cache misses what the chats took: 15 s after the last answer the idle ones rest, one a turn, the newest stays
        auto now = steady_clock::now();
        bool missing = false;
        Rig r(device, 4, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            sc.clock = [&now] { return now; };
            hc.idle_give_s = 300;
            hc.cache_short = [&] { return missing; };
        });
        const auto rested = [&](int seed) {
            for (const conv::Record* x : r.store->records())
                if (x->fed.size() >= 20 && std::equal(x->fed.begin(), x->fed.begin() + 20, prompt_of(seed, 20).begin())) return x->tier == conv::Tier::host;
            return false;
        };
        for (const int seed : {71, 72, 73}) {
            now += seconds(14);
            r.submit(0, prompt_of(seed, 20 + seed), 4);
            r.run();
        }
        now += seconds(20);
        CHECK(!r.loop->step());   // (nothing is missing)
        missing = true;
        now -= seconds(6);
        CHECK(!r.loop->step());
        now += seconds(1);
        r.submit(1, prompt_of(74, 20), 30);   // not while a row runs
        while (r.ev.s[1].toks.size() < 3) r.loop->step();
        now += seconds(16);
        r.loop->step();
        CHECK(r.store->stats().parks == 0);
        r.run();
        CHECK(!r.loop->step());
        now += seconds(15);
        CHECK(r.loop->step() && rested(71) && !rested(72) && !rested(73));
        CHECK(r.loop->step() && rested(72) && !rested(73));
        CHECK(r.loop->step() && rested(73) && !rested(74) && !r.loop->step());
    }
    {   // the RAM for chats is full: the chat stays on the card, or goes to its file when that is current
        auto now = steady_clock::now();
        const std::string dir = temp_dir("rest", device);
        uint64_t need = 0;   // what the parked chat would take
        {
            Rig r(device, 1, 0);
            r.submit(0, p1, 8);
            r.run();
            need = r.store->device_bytes(*r.store->records().at(0)) + r.store->host_bytes();
        }
        for (const bool saved : {false, true}) {
            Rig r(device, 1, 0, 4, 64, saved ? dir : "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                sc.keep_bytes = need - 1;
                hc.idle_give_s = 10;
                hc.save_delay_s = 1000;
            });
            r.submit(0, p1, 8);
            r.run();
            std::string err;
            conv::Record* x = r.store->records().at(0);
            CHECK(x->tier == conv::Tier::device);
            if (saved) CHECK(r.store->save(*x, err));
            now += seconds(11);
            r.loop->step();
            CHECK(x->tier == (saved ? conv::Tier::file : conv::Tier::device));
        }
        {   // tried every 15 s, and still saved in its time, by which it can go: a rest that fails moves neither the save's clock nor who the newest is
            std::filesystem::remove_all(dir);
            uint64_t keep = 0;   // both chats' checkpoints, and not the cells of one more
            {
                Rig q(device, 4, 0);
                for (const int seed : {75, 76}) q.submit(0, prompt_of(seed, 20), 4), q.run();
                keep = q.store->device_bytes(*q.store->records().at(0)) + q.store->host_bytes() - 1;
            }
            Rig r(device, 4, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                sc.keep_bytes = keep;
                hc.idle_give_s = 120;
                hc.save_delay_s = 120;
                hc.cache_short = [] { return true; };
            });
            for (const int seed : {75, 76}) {
                now += seconds(1);
                r.submit(0, prompt_of(seed, 20), 4);
                r.run();
            }
            conv::Record *x = r.store->records().at(0), *y = r.store->records().at(1);
            const auto ended = x->idle_at, newest = y->idle_at;
            for (int i = 0; i < 119; ++i) now += seconds(1), r.loop->step();
            CHECK(x->tier == conv::Tier::device && y->tier == conv::Tier::device && x->idle_at == ended && y->idle_at == newest);
            std::string err;
            CHECK(r.store->save(*x, err) && r.store->save(*y, err));
            now -= seconds(60);   // (long before idle_give_s)
            x->kept_at = y->kept_at = {};
            r.loop->step();
            CHECK(x->tier == conv::Tier::file && y->tier == conv::Tier::device);
        }
        {   // a save that fails is tried again a delay later, and its chat does not count as the newest
            std::filesystem::remove_all(dir);
            Rig r(device, 4, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                hc.save_delay_s = 120;
            });
            r.submit(0, prompt_of(77, 20), 4);
            r.run();
            conv::Record* x = r.store->records().at(0);
            const auto ended = x->idle_at;
            std::filesystem::remove_all(dir);
            std::ofstream(dir) << "x";   // (no folder there: every write fails)
            r.submit(1, prompt_of(78, 20), 1500);   // (an answer runs on: every turn looks for due saves)
            now += seconds(121);
            for (int i = 0; i < 200 && x->unsaved_at != now; ++i) r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(x->unsaved_at == now && x->idle_at == ended && x->dirty && r.store->stats().saves == 0);
            const auto failed = now;
            now += seconds(119);
            for (int i = 0; i < 5; ++i) r.loop->step();
            CHECK(x->unsaved_at == failed && !x->save);
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            now += seconds(2);
            for (int i = 0; i < 200 && r.store->stats().saves == 0; ++i) r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(r.store->stats().saves == 1 && !x->dirty && x->idle_at == ended);
        }
        std::filesystem::remove_all(dir);
    }
}

// The session folder's disk stands still: the other chats do not.
void disk_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), disk" : "host seat, disk";
    const auto p1 = prompt_of(41, 60), p2 = prompt_of(42, 20);
    const std::string dir = temp_dir("disk", device);
    std::atomic<bool> stuck{false};
    std::atomic<int> waiting{0};
    auto set = [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
        hc.save_delay_s = 0;
        sc.io_tap = [&](bool) {
            ++waiting;
            while (stuck) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            --waiting;
        };
    };
    auto until = [](const std::function<bool()>& f) {
        for (int i = 0; i < 20000 && !f(); ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
        return f();
    };
    std::vector<int32_t> next;
    {
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 8);
        r.run();
        next = cat(cat(p1, r.ev.s[0].toks), prompt_of(43, 4));
        stuck = true;
        r.submit(1, p2, 200);
        CHECK(until([&] { return r.loop->step(), waiting > 0; }));   // p1's save is on its way and stands still
        r.run();
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 200) && r.store->stats().saves == 0);
        stuck = false;   // (the save of a chat that goes on is given up, never waited to its end)
        r.submit(2, next, 6);
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) next.size() - 5 && r.ev.s[2].toks == toy::toy_greedy(next, 6));
        r.store->save_all();
        next = cat(cat(next, r.ev.s[2].toks), prompt_of(44, 4));
    }
    {   // its file comes back slowly: only its own request waits
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        CHECK(r.store->records().size() == 2);
        stuck = true;
        r.submit(0, next, 6);
        r.submit(1, prompt_of(45, 12), 200);
        for (int i = 0; i < 400 && r.ev.s[1].finish.empty(); ++i) r.loop->step();
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt_of(45, 12), 200) && r.ev.s[0].toks.empty());
        stuck = false;
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 5 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
        CHECK(r.store->stats().loads == 1);
        r.store->save_all();
    }
    for (const int savers : {1, 1 << 30}) {   // engines that save to one disk at once: each allows the time of all
        Rig r(device, 1, 0, 4, 64, dir + "-savers", 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) { hc.save_delay_s = 100, sc.savers = savers; });
        r.submit(0, p1, 8);
        r.run();
        CHECK(r.store->exit_save_s() == (savers == 1 ? 10.0 : 600.0));   // (exit_save_budget_s's bounds)
    }
    for (const int how : {0, 1, 2}) {   // turn saves: only between answers; not of short chats; and no save at the exit
        std::error_code ec;
        const std::string d = dir + "-quiet";
        std::filesystem::remove_all(d, ec);
        Rig r(device, 2, 0, 4, 64, d, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            hc.save_quiet = how == 1;
            hc.save_min_tokens = how == 2 ? 100 : 0;
        });
        r.submit(0, p1, 8);     // 68 tokens at its end
        r.submit(1, p2, 200);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        const conv::Record* x = nullptr;
        for (const conv::Record* c : r.store->records())
            if (!c->busy) x = c;
        CHECK(x != nullptr);
        for (int i = 0; i < 5; ++i) r.loop->step();
        CHECK(r.ev.s[1].finish.empty() && (x->save != nullptr || !x->dirty) == (how == 0));
        r.run();
        std::thread t([&] { r.loop->run(); });   // (at rest the loop's own thread begins it)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        r.loop->quit();
        t.join();
        r.store->save_all(/*under_way_only=*/true);
        CHECK(x->dirty == (how == 2));
        std::filesystem::remove_all(d, ec);
    }
    {   // the day's write budget: the save that passes it is the last at a turn; the end still writes
        std::error_code ec;
        const std::string d = dir + "-budget";
        std::filesystem::remove_all(d, ec);
        Rig r(device, 2, 0, 4, 64, d, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            sc.write_budget = 1;
        });
        r.submit(0, p1, 8);
        r.submit(1, p2, 200);   // (turn saves begin beside it)
        while (r.ev.s[0].finish.empty()) r.loop->step();
        for (int i = 0; i < 20 && !r.store->stats().saves; ++i) {
            r.loop->step();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        CHECK(r.store->stats().saves == 1 && r.ev.s[1].finish.empty());
        r.ev.s[0].finish.clear();
        r.submit(0, cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(20, 5)), 8);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        for (int i = 0; i < 5; ++i) r.loop->step();
        CHECK(r.ev.s[1].finish.empty() && r.store->stats().saves == 1 && !r.store->io_pending());
        r.run();
        r.store->save_all();
        CHECK(r.store->stats().saves > 1);
        std::filesystem::remove_all(d, ec);
    }
    {   // cancelled while its file is read: the conversation stays, the next request has it
        Rig r(device, 1, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        const auto again = cat(cat(next, toy::toy_greedy(next, 6)), prompt_of(46, 3));
        stuck = true;
        r.submit(0, again, 6);
        for (int i = 0; i < 5; ++i) r.loop->step();
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle());
        stuck = false;
        r.submit(1, again, 6);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) again.size() - 4 && r.ev.s[1].toks == toy::toy_greedy(again, 6));
    }
    {   // the loop's own thread, asleep between the threads' news: the save lands without another request
        Rig r(device, 1, 0, 4, 64, "", 7);
        Rig q(device, 1, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.save_delay_s = 0; });
        const auto files = [&] {
            int n = 0;
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(dir, ec)) n += e.path().extension() == ".sgcv";
            return n;
        };
        const int before = files();
        std::thread t([&] { q.loop->run(); });
        q.submit(0, prompt_of(47, 40), 5);
        CHECK(until([&] { return files() > before; }));
        q.loop->quit();
        t.join();
    }
    std::filesystem::remove_all(dir);
}

void cases(bool device) {
    g_seat = device ? "device seat (gpu::fake)" : "host seat";
    const auto p1 = prompt_of(1, 23), p2 = prompt_of(2, 40);
    {   // greedy, then the same with drafting
        Rig a(device, 2, 0), b(device, 2, 3);
        a.submit(0, p1, 30);
        b.submit(0, p1, 30);
        a.run();
        b.run();
        CHECK(a.ev.s[0].toks == toy::toy_greedy(p1, 30));
        CHECK(b.ev.s[0].toks == toy::toy_greedy(p1, 30));
        CHECK(a.ev.s[0].finish == "length");
        CHECK(b.ev.s[0].accepted > 0 && b.ev.s[0].accepted < b.ev.s[0].offered);
        CHECK(b.loop->stats().steps < a.loop->stats().steps);
        std::fprintf(stderr, "[%s] greedy: %llu steps plain, %llu drafting (accepted %lld / %lld)\n", g_seat,
                     (unsigned long long) a.loop->stats().steps, (unsigned long long) b.loop->stats().steps,
                     (long long) b.ev.s[0].accepted, (long long) b.ev.s[0].offered);
    }
    {   // the picker's rows and the host's in one step: the same tokens, greedy and sampled; a dead picker: the host's
        for (const bool broken : {false, true}) {
            TestPicker k;
            k.broken = broken;
            Rig a(device, 2, 3), b(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, &k);
            for (Rig* r : {&a, &b}) {
                r->submit(0, p1, 40);
                r->submit(1, p2, 40, -1, 0.9, 77);
                r->run();
            }
            CHECK(a.ev.s[0].toks == b.ev.s[0].toks && a.ev.s[1].toks == b.ev.s[1].toks);
            CHECK(b.ev.s[1].toks.size() == 40);
            const auto& st = b.loop->stats();
            CHECK(k.reserved == 1 && k.calls > 0 && st.picks_host > 0 && st.picks_differ == 0);
            CHECK(broken ? st.picks_card == 0 : st.picks_card > st.picks_host);
            CHECK(a.loop->stats().picks_card == 0);
        }
    }
    {   // two rows in one step; a third waits for a row
        Rig r(device, 2, 3);
        r.submit(0, p1, 40);
        r.submit(1, p2, 40);
        r.submit(2, prompt_of(3, 9), 10);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 40));
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 40));
        CHECK(r.ev.s[2].toks == toy::toy_greedy(prompt_of(3, 9), 10));
        CHECK(r.ev.s[2].waited);
        CHECK(r.loop->stats().max_rows_seen == 2);
    }
    // steps under way at once: every chat's tokens as alone, joins, a stop and a read beside them, a step that fails
    for (const int lanes : {2, 3})
        for (const int how : {0, 1, 2, 3}) {   // 2: a chat keeps its lane
            const bool slow = how & 1;
            auto rig = [&](int rows) {
                return std::make_unique<Rig>(device, rows, 3, 8, 64, "", 7, -1, toy::kContext, nullptr, 2048,
                                             [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.keep_lanes = (how & 2) != 0; }, lanes);
            };
            auto of = [&](Rig& r) -> LanedModel& { return static_cast<LanedModel&>(*r.model); };
            auto a = rig(5);
            of(*a).slow = slow;
            for (int i = 0; i < 5; ++i) a->submit(i, prompt_of(30 + i, 9 + 11 * i), 80 + 6 * i, -1, i % 2 ? 0.9 : 0, 100 + i);
            for (int i = 0; i < 9; ++i) a->loop->step();
            a->loop->cancel(3);
            a->submit(5, prompt_of(40, 90), 20);
            a->run();
            for (int i = 0; i < 6; ++i) {   // each one alone, one step at a time
                Rig one(device, 1, 0);
                one.submit(0, i < 5 ? prompt_of(30 + i, 9 + 11 * i) : prompt_of(40, 90), i < 5 ? 80 + 6 * i : 20, -1,
                           i < 5 && i % 2 ? 0.9 : 0, 100 + i);
                one.run();
                const auto &got = a->ev.s[i].toks, &want = one.ev.s[0].toks;
                CHECK(got.size() <= want.size() && std::equal(got.begin(), got.end(), want.begin()));
                CHECK(a->ev.s[i].finish == (i == 3 ? "cancel" : "length") && (i == 3) == (got.size() < want.size()));
            }
            CHECK(of(*a).wrong == 0 && of(*a).most == lanes && of(*a).under.empty());
            CHECK(a->loop->stats().max_rows_seen <= (5 + lanes - 1) / lanes);   // an even share
            auto b = rig(4);   // a lone chat: one lane, the same path
            b->submit(0, p1, 30);
            b->run();
            CHECK(b->ev.s[0].toks == toy::toy_greedy(p1, 30) && of(*b).most == 1 && of(*b).wrong == 0);
            auto f = rig(4);   // the failed step's chats end, the other lane's go on
            of(*f).slow = slow;
            of(*f).fail_at = 6;
            for (int i = 0; i < 4; ++i) f->submit(i, prompt_of(50 + i, 12), 30);
            f->run();
            int ended = 0;
            for (int i = 0; i < 4; ++i) {
                if (f->ev.s[i].finish == "error") ++ended;
                else CHECK(f->ev.s[i].toks == toy::toy_greedy(prompt_of(50 + i, 12), 30));
            }
            CHECK(ended >= 1 && ended < 4 && of(*f).wrong == 0);
            auto g = rig(6);   // no memory for one row's growth: that chat alone ends, with the reason
            of(*g).slow = slow;
            of(*g).refuse_at = 6;
            for (int i = 0; i < 6; ++i) g->submit(i, prompt_of(50 + i, 12), 30);
            g->run();
            ended = 0;
            for (int i = 0; i < 6; ++i) {
                const Rec::S& c = g->ev.s[i];
                ended += !c.error.empty();
                CHECK(c.error.empty() ? c.toks == toy::toy_greedy(prompt_of(50 + i, 12), 30) : c.error.find("no VRAM is left") != std::string::npos);
            }
            CHECK(ended == 1 && of(*g).refused_rows == 1 && of(*g).wrong == 0 && of(*g).under.empty());
        }
    for (const int chats : {1, 2, 3, 4, 5}) {   // two groups only with two chats each; below that one holds them all
        Rig r(device, 5, 3, 8, 64, "", 7, -1, toy::kContext, nullptr, 2048, {}, 2, 2);
        for (int i = 0; i < chats; ++i) r.submit(i, prompt_of(60 + i, 7), 30);
        r.run();
        for (int i = 0; i < chats; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(60 + i, 7), 30));
        const LanedModel& m = static_cast<LanedModel&>(*r.model);
        CHECK(m.wrong == 0 && m.most == (chats < 4 ? 1 : 2));
        CHECK(r.loop->stats().max_rows_seen <= 3);
    }
    {   // cancel one row mid-decode: the other goes on
        Rig r(device, 2, 0);
        r.submit(0, p1, 200);
        r.submit(1, p2, 30);
        for (int i = 0; i < 12; ++i) r.loop->step();
        r.loop->cancel(0);
        r.run();
        CHECK(r.ev.s[0].finish == "cancel");
        CHECK(r.ev.s[0].toks.size() < 200);
        const auto ref = toy::toy_greedy(p1, 200);
        CHECK(std::equal(r.ev.s[0].toks.begin(), r.ev.s[0].toks.end(), ref.begin()));
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 30));
        // a late cancel of a finished handle, then a new request on that handle in the same drain: it runs
        r.loop->cancel(1);
        r.submit(1, p1, 5);
        r.run();
        CHECK(r.ev.s[1].finish == "length");
    }
    {   // continuation: the next turn reuses the whole history; an edited reply reuses the checkpoint
        Rig r(device, 2, 3);
        r.submit(0, p1, 12);
        r.run();
        const auto reply = r.ev.s[0].toks;
        const auto t2 = cat(cat(p1, reply), prompt_of(4, 5));
        r.submit(1, t2, 12);
        r.run();
        CHECK(r.ev.s[1].mode == "continue");
        CHECK(r.ev.s[1].reused == (int64_t) (p1.size() + reply.size() - 1));   // the last reply token was not fed
        CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 12));
        auto edited = r.ev.s[1].toks;   // the client re-renders turn 2's reply differently
        edited[2] = (edited[2] + 5) % toy::kVocab;
        const auto t3 = cat(cat(t2, edited), prompt_of(5, 4));
        r.submit(2, t3, 12);
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) t2.size() - 1);   // the checkpoint: one before the prompt's end
        CHECK(r.ev.s[2].toks == toy::toy_greedy(t3, 12));
        CHECK(r.ev.s[2].error.empty());
    }
    {   // F5: the checkpoint before the prompt's last turn start - a next turn whose template re-renders the
        // previous reply's header reuses the history up to it; a regenerate reuses all but the last token
        const int32_t T = 250;
        Rig r(device, 1, 3, 4, 64, "", 7, T);
        const auto sys = prompt_of(20, 40), u1 = prompt_of(21, 9), u2 = prompt_of(22, 6);
        const auto turn1 = cat(cat(cat(cat(sys, {T}), u1), {T, 65, 66}), {});   // ... <T> assistant <think>
        r.submit(0, turn1, 10);
        r.run();
        const auto reply = r.ev.s[0].toks;
        // the next request renders turn 1's reply without the <think> (66) its generation prompt had
        const auto turn2 = cat(cat(cat(cat(cat(cat(sys, {T}), u1), {T, 65}), reply), cat({T}, u2)), {T, 65, 66});
        r.submit(1, turn2, 8);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) (sys.size() + 1 + u1.size()));   // up to turn 1's last <T>
        CHECK(r.ev.s[1].toks == toy::toy_greedy(turn2, 8));
        r.submit(2, turn2, 8);   // a regenerate: the same prompt again
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) turn2.size() - 3);   // up to its last <T>
        CHECK(r.ev.s[2].toks == toy::toy_greedy(turn2, 8));
        Rig q(device, 1, 3);   // no turn token: a regenerate reuses all but the prompt's last token
        q.submit(0, p2, 6);
        q.run();
        q.submit(1, p2, 6, -1, 0.9, 7);
        q.run();
        CHECK(q.ev.s[1].reused == (int64_t) p2.size() - 1);
        CHECK(q.ev.s[1].error.empty() && q.ev.s[1].toks.size() == 6);
    }
    {   // the shared opening: root_scan's positions
        const int32_t T = 250;
        auto at = [&](std::vector<int32_t> p, int64_t least = 1) { return conv::root_scan(p, T, least); };
        CHECK(at({T, 1, 9, 9, T, 2, 9, T, 3}) == 4);
        CHECK(at({7, T, 1, 9, 9, T, 2, 9}) == 5);         // a BOS before the first turn
        CHECK(at({T, 1, 9, T, 1, 9, T, 2, 9}) == 6);      // two system turns
        CHECK(at({7, 8, 9, 9, T, 2, 9}) == 4);            // the opening is no turn (Mistral's shape)
        CHECK(at({T, 1, 9, 9, T, 2, 9}, 5) == -1);        // too short to keep
        CHECK(at({T, 1, 9, 9}) == -1 && at({9, 9}) == -1 && at({T}) == -1 && at({}) == -1);
        CHECK(conv::root_scan(std::vector<int32_t>{T, 1, 9, T, 2}, -1, 1) == -1);
    }
    {   // a new chat takes the shared opening of an earlier one, whatever became of that one
        const int32_t T = 250;
        auto low = [](std::vector<int32_t> p) {
            for (int32_t& t : p) t %= 240;
            return p;
        };
        auto chat = [&](int sys, int user, int n = 60) {
            return cat(cat(cat({T, 1}, low(prompt_of(sys, n))), cat({T, 2}, low(prompt_of(user, 15)))), {T, 3});
        };
        auto rig = [&](int rows, std::string dir = "", int keep = 64) {
            return std::make_unique<Rig>(device, rows, 3, 4, keep, dir, 7, T, toy::kContext, nullptr, 32);
        };
        const auto a = chat(20, 21), b = chat(20, 22), c = chat(20, 23), other = chat(30, 21);
        const int64_t k = 62;
        {
            auto r = rig(2);
            r->submit(0, a, 12);
            r->run();
            CHECK(r->ev.s[0].reused == 0 && r->store->stats().roots == 1);
            r->submit(1, b, 12);
            r->run();
            CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
            r->submit(2, other, 12);   // another system prompt: its own
            r->run();
            CHECK(r->ev.s[2].reused == 0 && r->ev.s[2].toks == toy::toy_greedy(other, 12));
            CHECK(r->store->stats().roots == 2 && r->store->stats().root_uses == 1);
            const auto next = cat(cat(b, r->ev.s[1].toks), {T, 2, 5, T, 3});   // the chat over it goes on as any
            r->submit(3, next, 12);
            r->run();
            CHECK(r->ev.s[3].reused == (int64_t) b.size() + 11 && r->ev.s[3].toks == toy::toy_greedy(next, 12));
            for (conv::Record* x : r->store->records())   // the donor (and every chat) gone
                if (!x->root) r->store->drop(*x);
            r->submit(4, c, 12);
            r->run();
            CHECK(r->ev.s[4].reused == k && r->ev.s[4].toks == toy::toy_greedy(c, 12));
            r->mem->bad_copies = 1;   // the copy fails: read anew
            r->submit(5, a, 12);
            r->run();
            CHECK(r->ev.s[5].reused == 0 && r->ev.s[5].toks == toy::toy_greedy(a, 12) && r->ev.s[5].error.empty());
            for (int s = 40; s < 52; ++s) r->submit(s, chat(s, 21), 2);   // more openings than are kept
            r->run();
            int roots = 0;
            for (const conv::Record* x : r->store->records()) roots += x->root;
            CHECK(roots == 8);
        }
        {   // two chats at once: the opening is read once
            auto r = rig(2);
            r->submit(0, a, 12);
            r->submit(1, b, 12);
            r->run();
            CHECK(r->ev.s[0].reused == 0 && r->ev.s[1].reused == k);
            CHECK(r->ev.s[0].toks == toy::toy_greedy(a, 12) && r->ev.s[1].toks == toy::toy_greedy(b, 12));
            CHECK(r->loop->stats().prefill_tokens == a.size() + b.size() - (size_t) k);
        }
        {   // ... and its reader cancelled half way: the other reads it itself
            auto r = rig(2);
            r->submit(0, a, 12);
            r->submit(1, b, 12);
            for (int i = 0; i < 3; ++i) r->loop->step();
            r->loop->cancel(0);
            r->run();
            CHECK(r->ev.s[0].finish == "cancel" && r->ev.s[1].reused == 0);
            CHECK(r->ev.s[1].toks == toy::toy_greedy(b, 12));
        }
        {   // the opening survives a restart, and room for one conversation in memory
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-root-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            {
                auto r = rig(1, dir, 1);
                r->submit(0, a, 6);
                r->run();
                r->submit(1, other, 6);
                r->run();
                r->store->save_all();
            }
            auto r = rig(1, dir, 1);
            r->submit(0, c, 12);
            r->run();
            CHECK(r->ev.s[0].reused == k && r->ev.s[0].toks == toy::toy_greedy(c, 12));
            std::filesystem::remove_all(dir);
        }
        for (int how = 0; how < 3; ++how) {   // the folder's disk: room; short, two old files leave; short beyond them all
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-cap-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            {
                auto r = rig(1, dir);
                r->submit(0, a, 6);
                r->submit(1, other, 6);
                r->run();
                r->store->save_all();
            }
            uint64_t held = 0;
            for (const auto& e : std::filesystem::directory_iterator(dir)) held += e.file_size();
            auto used = [&] {
                uint64_t n = 0;
                for (const auto& e : std::filesystem::directory_iterator(dir)) n += e.file_size();
                return n;
            };
            Rig r(device, 1, 3, 4, 64, dir, 7, T, toy::kContext, nullptr, 32, [&](conv::StoreConfig& sc, sched::HostConfig&) {
                sc.dir_keep_free = how == 2 ? 1ull << 40 : 1000;
                sc.disk_free = [&, how] { return how == 0 ? 1ull << 30 : 1000 + held - used(); };
            });
            CHECK(r.store->records().size() == 4);
            r.submit(0, prompt_of(3, 20), 4);
            r.run();
            r.store->save_all();
            int files = 0, mem = 0;
            for (const conv::Record* x : r.store->records()) (x->tier == conv::Tier::file ? files : mem) += 1;
            const bool written = !r.store->records().empty() && !r.store->records().back()->dirty;
            CHECK(mem == 1 && written == (how != 2));
            CHECK(how == 1 ? files >= 1 && files < 4 : files == 4);   // (a write that cannot fit deletes nothing)
            if (how == 1) CHECK(used() <= held);
            std::filesystem::remove_all(dir);
        }
        {   // a short opening is not kept
            Rig r(device, 1, 3, 4, 64, "", 7, T, toy::kContext, nullptr, 100);
            r.submit(0, a, 4);
            r.run();
            CHECK(r.store->stats().roots == 0);
        }
    }
    {   // park + restore: resident 1, two conversations taking turns
        Rig r(device, 1, 2, /*resident=*/1);
        std::vector<int32_t> h[2] = {p1, p2};
        int slot = 0;
        for (int turn = 0; turn < 3; ++turn)
            for (int c = 0; c < 2; ++c) {
                r.submit(slot, h[c], 9);
                r.run();
                CHECK(r.ev.s[slot].toks == toy::toy_greedy(h[c], 9));
                CHECK(turn == 0 || r.ev.s[slot].reused > 0);
                h[c] = cat(cat(h[c], r.ev.s[slot].toks), prompt_of(slot + 7, 3));
                ++slot;
            }
        CHECK(r.store->stats().parks >= 4 && r.store->stats().restores >= 4);
        std::fprintf(stderr, "[%s] park: %llu parks, %llu restores, %llu grows\n", g_seat,
                     (unsigned long long) r.store->stats().parks, (unsigned long long) r.store->stats().restores,
                     (unsigned long long) r.store->stats().grows);
    }
    {   // the session dir: keep 1 saves the older one, a restart reads the dir, the continuation comes from the file
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> next;
        {
            Rig r(device, 1, 0, 4, /*keep=*/1, dir);
            r.submit(0, p1, 8);
            r.run();
            next = cat(cat(p1, r.ev.s[0].toks), prompt_of(9, 4));
            r.submit(1, p2, 8);
            r.run();
            r.store->wait_io();
            CHECK(r.store->stats().saves >= 1);
            r.store->save_all();
        }
        Rig r(device, 1, 0, 4, 1, dir);
        CHECK(r.store->records().size() == 2);
        r.submit(0, next, 10);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 4 - 1);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
        CHECK(r.store->stats().loads == 1);
        std::filesystem::remove_all(dir);
    }
    {   // a device lost in a later turn: the chat's last save stays, and it comes back from it after the restart; a failed
        // read on a device that answers takes the save along, as ever
        for (const bool sticky : {false, true})
            for (const bool read : {false, true}) {
                const std::string dir = (std::filesystem::temp_directory_path() /
                                         ("host_loop_test-lost-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
                std::filesystem::remove_all(dir);
                std::vector<int32_t> next;
                {
                    Rig r(device, 1, 0, 4, 4, dir);
                    r.submit(0, p1, 8);
                    r.run();
                    next = cat(cat(p1, r.ev.s[0].toks), prompt_of(9, 4));
                    r.store->save_all();
                    toy::faults() = toy::Faults{read ? 0 : 2, sticky, false, read};
                    r.submit(1, next, 10);
                    r.run();
                    CHECK(r.ev.s[1].finish == "error" && r.ev.lost_msg.empty() == !sticky);
                }
                toy::faults() = toy::Faults{};
                Rig r(device, 1, 0, 4, 4, dir);
                CHECK(r.store->records().size() == (sticky ? 1u : 0u));
                r.submit(0, next, 10);
                r.run();
                CHECK(r.ev.s[0].reused == (sticky ? (int64_t) next.size() - 4 - 1 : 0));
                CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
                std::filesystem::remove_all(dir);
            }
    }
    {   // F3: the reply-start checkpoint survives a restart (an edited reply after it reuses the checkpoint)
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-ck-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> reply;
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, p1, 8);
            r.run();
            reply = r.ev.s[0].toks;
            r.store->save_all();
        }
        Rig r(device, 1, 0, 4, 4, dir);
        reply[1] = (reply[1] + 3) % toy::kVocab;
        const auto t2 = cat(cat(p1, reply), prompt_of(11, 3));
        r.submit(0, t2, 6);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].reused == (int64_t) p1.size() - 1);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(t2, 6));
        std::filesystem::remove_all(dir);
    }
    {   // F6: a memory shortage while a saved conversation comes back keeps it (file and parked bytes)
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-sh-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> next[2];
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, p1, 8);
            r.run();
            next[0] = cat(cat(p1, r.ev.s[0].toks), prompt_of(12, 3));
            r.store->save_all();
        }
        {
            Rig r(device, 1, 0, 4, 4, dir);   // the file tier
            r.mem->short_ = true;
            r.submit(0, next[0], 4);
            r.run();
            CHECK(r.ev.s[0].finish == "error" && r.ev.s[0].held);   // it waited, nothing came: the conversation stays
            r.mem->short_ = false;
            CHECK(r.store->records().size() == 1 && r.store->records()[0]->tier == conv::Tier::host);
            r.submit(1, next[0], 4);
            r.run();
            CHECK(r.ev.s[1].reused == (int64_t) next[0].size() - 3 - 1);
            CHECK(r.ev.s[1].toks == toy::toy_greedy(next[0], 4));
        }
        {
            Rig r(device, 1, 0, /*resident=*/1, 4, "");   // the host tier: a parked conversation
            r.submit(0, p1, 8);
            r.run();
            next[0] = cat(cat(p1, r.ev.s[0].toks), prompt_of(13, 3));
            r.submit(1, p2, 8);
            r.run();
            next[1] = cat(cat(p2, r.ev.s[1].toks), prompt_of(14, 3));
            r.submit(2, next[1], 2);   // p2 resident, p1 parked
            r.run();
            r.mem->bad_copies = 1;     // p1's bytes do not go back: the record stays parked
            r.submit(3, next[0], 4);
            r.run();
            CHECK(r.ev.s[3].reused == 0);
            CHECK(r.store->records().size() == 3);   // p1's parked record stays beside the one read anew
            bool kept = false;
            for (conv::Record* x : r.store->records())
                kept |= x->tier == conv::Tier::host && x->fed.size() == next[0].size() - 4;
            CHECK(kept);
        }
        std::filesystem::remove_all(dir);
    }
    if (conv::log_supported()) {   // the newest save of a chat's file is damaged: its next turn goes on from the save before it
        const std::string dir = temp_dir("older", device);
        const auto grow = [&](const std::vector<int32_t>& p) {
            Rig r(device, 1, 0, 4, 64, dir);
            r.submit(0, p, 8);
            r.run();
            CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 8));
            r.store->save_all();
            return r.ev.s[0].reused;
        };
        const auto t2 = cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(16, 9));
        const auto t3 = cat(cat(t2, toy::toy_greedy(t2, 8)), prompt_of(17, 9));
        grow(p1);
        CHECK(grow(t2) == (int64_t) t2.size() - 10);
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            conv::LogFile f;
            conv::LogCommit c;
            std::string err;
            uint8_t b = 0;
            CHECK(f.open(e.path().string(), true) && conv::log_open(f, c, err) && c.seq == 2 && f.read(&b, 1, c.off - 1));
            b ^= 1;
            CHECK(f.write(&b, 1, c.off - 1));
        }
        CHECK(grow(t3) == (int64_t) t2.size() - 10);
        std::filesystem::remove_all(dir);
    }
    {   // F10: a corrupt session file (a huge blob length; a blob shorter than its part) is refused, never
        // allocated or restored: the request reads anew
        for (int how = 0; how < 2; ++how) {
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-bad-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            std::vector<int32_t> next;
            {
                Rig r(device, 1, 0, 4, 4, dir, 7, -1, toy::kContext, nullptr, 2048, [](conv::StoreConfig& sc, sched::HostConfig&) { sc.append = false; });
                r.submit(0, p1, 8);
                r.run();
                next = cat(cat(p1, r.ev.s[0].toks), prompt_of(15, 3));
                r.store->save_all();
            }
            std::filesystem::path f;
            for (const auto& e : std::filesystem::directory_iterator(dir)) f = e.path();
            std::vector<char> b;
            {
                std::ifstream in(f, std::ios::binary);
                b.assign(std::istreambuf_iterator<char>(in), {});
            }
            auto u64 = [&](size_t at) {
                uint64_t v;
                std::memcpy(&v, b.data() + at, 8);
                return v;
            };
            size_t at = 8;
            at += 8 + u64(at);              // identity
            at += 8;                        // hint
            at += 8 + 4 * u64(at);          // fed
            at += 8 + 4 * u64(at);          // ckpt tokens
            at += 8;                        // the parts' count; `at` is the first blob's length
            if (how == 0) {
                const uint64_t huge = 1ull << 62;
                std::memcpy(b.data() + at, &huge, 8);
            } else {
                const uint64_t m = u64(at) - 4;
                std::memcpy(b.data() + at, &m, 8);
                b.erase(b.begin() + (std::ptrdiff_t) (at + 8 + m), b.begin() + (std::ptrdiff_t) (at + 8 + m + 4));
            }
            {
                std::ofstream o(f, std::ios::binary | std::ios::trunc);
                o.write(b.data(), (std::streamsize) b.size());
            }
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, next, 5);
            r.run();
            CHECK(r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].reused == 0);
            CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 5));
            std::filesystem::remove_all(dir);
        }
    }
    {   // F4: near the context's end drafting gives "length", never an error - a row near its end beside a long
        // one (whose drafts widen the step), and a prompt one short of the context with drafting on
        for (int L = 1005; L <= 1012; ++L) {
            Rig r(device, 2, 3);
            const auto far = prompt_of(16, 30), near = prompt_of(L, L);
            r.submit(0, far, 900);
            r.submit(1, near, 100);
            r.run();
            CHECK(r.ev.s[1].error.empty() && r.ev.s[1].finish == "length");
            const auto ref = toy::toy_greedy(near, 100);
            CHECK(!r.ev.s[1].toks.empty() && std::equal(r.ev.s[1].toks.begin(), r.ev.s[1].toks.end(), ref.begin()));
            CHECK(r.ev.s[0].error.empty());
        }
        Rig r(device, 1, 3);
        const auto edge = prompt_of(17, toy::kContext - 3);
        r.submit(0, edge, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].finish == "length");
        CHECK(r.ev.s[0].toks == toy::toy_greedy(edge, (int) r.ev.s[0].toks.size()));
    }
    {   // F10 nit: a file saved under a larger context is kept (not served) by a host with a smaller one
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-ctx-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        const auto big = prompt_of(23, 300);
        std::vector<int32_t> next;
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, big, 8);
            r.run();
            next = cat(cat(big, r.ev.s[0].toks), prompt_of(24, 3));
            r.store->save_all();
        }
        {
            Rig r(device, 1, 0, 4, 4, dir, 7, -1, /*max_cells=*/256);
            CHECK(r.store->records().empty());
        }
        size_t files = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir)) files += e.path().extension() == ".sgcv";
        CHECK(files == 1);
        Rig r(device, 1, 0, 4, 4, dir);
        CHECK(r.store->records().size() == 1);
        r.submit(0, next, 4);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 4);
        std::filesystem::remove_all(dir);
    }
    {   // F9: the identity names the pack by content - the same name with other bytes is another identity
        const std::filesystem::path f = std::filesystem::temp_directory_path() /
                                        ("host_loop_test-pack-" + std::to_string(TEST_GETPID()) + ".gguf");
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto put = [&](char c) {
            std::ofstream o(f, std::ios::binary | std::ios::trunc);
            std::string body(3u << 20, 'x');
            body[(3u << 20) - 7] = c;   // in the last MiB
            o << body;
        };
        put('a');
        const std::string a = conv::spec_identity(spec, f.string());
        put('b');
        const std::string b = conv::spec_identity(spec, f.string());
        CHECK(a != b);
        CHECK(a == conv::spec_identity(spec, (put('a'), f.string())));
        std::filesystem::remove(f);
    }
    {   // F12: a failed step whose device still answers ends its rows only (D-054); one whose device does not
        // (a sticky error) ends the session (lost -> fatal), every request with it
        for (int sticky = 0; sticky < 2; ++sticky) {
            toy::faults() = toy::Faults{3, sticky == 1, false};
            Rig r(device, 2, 0, 4, 64, "", 64);   // (both prompts read in the first turn)
            r.submit(0, p1, 20);
            r.submit(1, p2, 20);
            r.submit(2, prompt_of(30, 5), 5);
            r.run();
            toy::faults() = toy::Faults{};
            CHECK(r.ev.s[0].finish == "error" && r.ev.s[1].finish == "error");
            if (sticky) {
                CHECK(!r.ev.lost_msg.empty());
                CHECK(r.ev.s[2].finish == "error");
            } else {
                CHECK(r.ev.lost_msg.empty());
                CHECK(r.ev.s[2].finish == "length" && r.ev.s[2].toks == toy::toy_greedy(prompt_of(30, 5), 5));
            }
        }
    }
    {   // a failed read: the prompt's own while the device answers ("prefill: ", which serve/host_copies.py refuses
        // for good), the device's when it does not (tried again on another copy)
        for (const bool sticky : {false, true}) {
            toy::faults() = toy::Faults{0, sticky, false, true};
            Rig r(device, 1, 0);
            r.submit(0, p1, 5);
            r.run();
            toy::faults() = toy::Faults{};
            CHECK(r.ev.s[0].finish == "error" && r.ev.lost_msg.empty() == !sticky);
            CHECK(r.ev.s[0].error.rfind(sticky ? "the device failed: prefill: " : "prefill: ", 0) == 0);
        }
    }
    {   // F13: no memory for the logits window: the loop says it is not ready and runs nothing
        auto gm = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto model = toy::make(sm::ModelConfig{});
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *gm, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.head_dev = gm->device_backed() ? 0 : -1;
        gm->short_ = true;
        sched::HostLoop loop(*model, spec, store, *gm, hc, ev);
        gm->short_ = false;
        CHECK(!loop.ready());
        sched::Submit sub;
        sub.slot = 0;
        sub.prompt = p1;
        sub.max_new = 4;
        loop.submit(std::move(sub));
        CHECK(!loop.step());
        CHECK(ev.s[0].toks.empty());
    }
    {   // sampled, seeded: repeats; stop ends the reply; a bad prompt fails alone
        Rig a(device, 2, 3), b(device, 2, 3);
        a.submit(0, p1, 25, -1, 0.8, 1234);
        b.submit(0, p1, 25, -1, 0.8, 1234);
        a.submit(1, {1, 2, 999}, 5);
        const auto ref = toy::toy_greedy(p2, 50);
        b.submit(1, p2, 50, ref[5]);
        a.run();
        b.run();
        CHECK(a.ev.s[0].toks == b.ev.s[0].toks && a.ev.s[0].toks.size() == 25);
        CHECK(a.ev.s[1].finish == "error" && !a.ev.s[1].error.empty());
        CHECK(b.ev.s[1].finish == "stop");
        CHECK(b.ev.s[1].toks == toy::toy_greedy(p2, 50, ref[5]));
    }
#if !defined(_WIN32)   // (the case's stderr capture is pipe / dup2 - POSIX-only; the Windows build does not
    // compile the tests - MAYA_BUILD_TESTS=OFF on every Windows path - and the case stays out of its reach)
    {   // nc-gl-draft-measure: the per-request draft line finish() prints - the fields the card tool reads
        // (tools/card_tests/draft_measure.py parses exactly this shape): tokens, steps, drafts offered and
        // accepted, the acceptance by position summing to them, and the solo-step timing fields.
        auto capture = [](const std::function<void()>& run) {
            std::string text;
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            const int saved = dup(STDERR_FILENO);
            if (pipe(fds) == 0 && saved >= 0) {
                dup2(fds[1], STDERR_FILENO);
                close(fds[1]);
                run();
                std::fflush(stderr);
                dup2(saved, STDERR_FILENO);
                char buf[4096];
                ssize_t got;
                while ((got = read(fds[0], buf, sizeof(buf))) > 0) text.append(buf, (size_t) got);
            }
            if (saved >= 0) close(saved);
            if (fds[0] >= 0) close(fds[0]);
            return text;
        };
        auto num_after = [](const std::string& s, const std::string& key) -> long long {
            const size_t p = s.find(key);
            if (p == std::string::npos) return -1;
            size_t i = p + key.size();
            while (i < s.size() && s[i] == ' ') ++i;
            return std::strtoll(s.c_str() + i, nullptr, 10);
        };
        auto done_line = [](const std::string& text) {
            const size_t p = text.find("[host] slot 0 done");
            if (p == std::string::npos) return std::string();
            const size_t e = text.find('\n', p);
            return text.substr(p, e == std::string::npos ? std::string::npos : e - p);
        };
        Rig r(device, 2, 3);
        r.submit(0, p1, 30);
        const std::string text = capture([&] { r.run(); });
        const std::string line = done_line(text);
        CHECK(!line.empty());
        CHECK(line.find("(length)") != std::string::npos);
        CHECK(line.find("30 tokens") != std::string::npos);
        CHECK(num_after(line, "drafts ") == r.ev.s[0].accepted);
        CHECK(num_after(line, " of ") == r.ev.s[0].offered);
        long long steps = -1;
        {   // "N tokens in T ms, S steps;"
            const size_t c = line.find(" ms, ");
            CHECK(c != std::string::npos);
            if (c != std::string::npos) steps = std::strtoll(line.c_str() + c + 5, nullptr, 10);
        }
        CHECK(steps > 0);
        {   // "S solo steps:" - the figure sits BEFORE the key (unlike the ones num_after reads)
            long long solo = -1;
            const size_t p = line.find("solo steps:");
            CHECK(p != std::string::npos);
            if (p != std::string::npos) {
                size_t i = p;
                while (i > 0 && line[i - 1] == ' ') --i;
                const size_t d0 = i;
                while (i > 0 && line[i - 1] >= '0' && line[i - 1] <= '9') --i;
                if (i < d0) solo = std::strtoll(line.c_str() + i, nullptr, 10);
            }
            CHECK(solo == steps);   // one row the whole time: every step was solo
        }
        CHECK(line.find("verify ") != std::string::npos && line.find(" ms/step, draft ") != std::string::npos);
        // the acceptance by position: every pair's sums are the request's accepted / offered
        {
            const size_t p = line.find("accepted by position ");
            CHECK(p != std::string::npos);
            long long ok_sum = 0, tested_sum = 0;
            size_t i = p + std::string("accepted by position ").size();
            const size_t e = line.find(';', i);
            CHECK(e != std::string::npos);
            bool any = false;
            while (i < e) {
                long long d = -1, ok = -1, tested = -1;
                int used = 0;
                const int got = std::sscanf(line.c_str() + i, "%lld:%lld/%lld%n", &d, &ok, &tested, &used);
                if (got != 3 || d < 1 || ok < 0 || tested < 0 || ok > tested) break;
                ok_sum += ok;
                tested_sum += tested;
                any = true;
                i += (size_t) used;
                while (i < e && line[i] == ' ') ++i;
            }
            CHECK(any);
            CHECK(ok_sum == r.ev.s[0].accepted);
            CHECK(tested_sum == r.ev.s[0].offered);
        }
        Rig off(device, 2, 0);
        off.submit(0, p1, 30);
        const std::string off_line = done_line(capture([&] { off.run(); }));
        CHECK(!off_line.empty());
        CHECK(off_line.find("drafts 0 of 0 accepted") != std::string::npos);
        CHECK(off_line.find("accepted by position none") != std::string::npos);
        CHECK(off_line.find("verify ") != std::string::npos);   // the plain step still carries its time
    }
#endif
}

#ifndef _WIN32
// The loop ends while the server still holds the pipe open: serve() returns with its reader ended, so the pipe's
// EOF after that finds nobody who would call the gone loop (it aborted at some shutdowns).
void reader_ends_with_the_loop() {
    for (int k = 0; k < 20; ++k) {
        int in[2], out[2];
        CHECK(pipe(in) == 0 && pipe(out) == 0);
        saguaro::serve::FrameIO io(in[0], out[1]);
        {
            Rig r(false, 1, 0);
            saguaro::serve::EngineServer es(io);
            std::thread q([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(2 * k));
                r.loop->quit();
            });
            es.serve(*r.loop);
            q.join();
        }
        close(in[1]);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (const int fd : {in[0], out[0], out[1]}) close(fd);
    }
}
#endif

}  // namespace

// A conversation leaves one loop for another (several engines of a model on one machine): its file changes hands by a
// rename, the other goes on from it as if it had read it, and what cannot move stays.
void move_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a move" : "host seat, a move";
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / ("host_loop_move_" + std::to_string(TEST_GETPID()) + (device ? "d" : "h"));
    fs::remove_all(base);
    auto files = [&](const char* d) {
        std::vector<std::string> f;
        if (fs::exists(base / d))
            for (const auto& e : fs::directory_iterator(base / d)) f.push_back(e.path().filename().string());
        return f;
    };
    {
        Rig a(device, 2, 3, 4, 64, (base / "a").string()), b(device, 2, 3, 4, 64, (base / "b").string());
        const auto p = prompt_of(1, 40);
        a.submit(0, p, 9);
        a.run();
        const auto next = cat(cat(p, a.ev.s[0].toks), {3, 4});
        auto sent = [&](Rig& r, int64_t id, const std::vector<int32_t>& ids) {
            r.ev.moved.clear();
            r.loop->send_out(id, ids);
            for (int i = 0; i < 20000 && r.ev.moved.empty(); ++i)
                if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
            CHECK(r.ev.moved.size() == 1 && r.ev.moved[0].id == id);
            return r.ev.moved.empty() ? conv::Sent{} : r.ev.moved[0];
        };
        CHECK(!sent(a, 7, prompt_of(9, 12)).ok);        // (nobody's)
        const conv::Sent f = sent(a, 8, next);
        CHECK(f.ok && fs::exists(f.file) && f.held == (int64_t) p.size() + 8);
        CHECK(!sent(a, 9, next).ok);                    // (gone from here)
        b.loop->take_in(f.file);
        b.submit(0, next, 12);
        b.run();
        CHECK(b.ev.s[0].reused == (int64_t) p.size() + 8);
        CHECK(b.ev.s[0].toks == toy::toy_greedy(next, 12));
        CHECK(!fs::exists(f.file) && files("a").empty() && files("b").size() == 1);
        // a running one stays
        const auto more = cat(cat(next, b.ev.s[0].toks), {5});
        b.submit(1, more, 400);
        while (b.ev.s[1].toks.empty()) b.loop->step();
        CHECK(!sent(b, 10, cat(cat(more, b.ev.s[1].toks), {6})).ok);
        b.run();
        CHECK(b.ev.s[1].toks == toy::toy_greedy(more, 400));
        // a file that is none of this model's stands
        fs::create_directories(base / "x");
        { std::ofstream(base / "x" / "conv-1.sgcv") << "SGCV0001 of another"; }
        b.loop->take_in((base / "x" / "conv-1.sgcv").string());
        b.submit(2, p, 3);
        b.run();
        CHECK(b.ev.s[2].finish == "length" && files("x").size() == 1);
    }
    {
        Rig a(device, 2, 0, 4, 64, "");                 // no folder: nothing leaves
        a.submit(0, prompt_of(1, 40), 4);
        a.run();
        a.loop->send_out(1, cat(cat(prompt_of(1, 40), a.ev.s[0].toks), {3}));
        for (int i = 0; i < 100 && a.ev.moved.empty(); ++i) a.loop->step();
        CHECK(a.ev.moved.size() == 1 && !a.ev.moved[0].ok);
    }
    fs::remove_all(base);
}

// A model whose first prefill / decode stands still until released: quit() lands while the loop is
// inside the call, as a SIGTERM does while a read is on the card.
struct SlowModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    std::atomic<bool> entered{false}, release{false}, decoding{false}, release_decode{false};
    int prefills = 0, decodes = 0;
    explicit SlowModel(std::unique_ptr<sm::Model> inner) : m(std::move(inner)) {}
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        if (prefills == 0) {
            entered.store(true);
            for (int i = 0; i < 5000 && !release.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ++prefills;
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override {
        if (decodes == 0) {
            decoding.store(true);
            for (int i = 0; i < 5000 && !release_decode.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ++decodes;
        return m->decode(s, o);
    }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    sm::vision::Tower* tower() override { return m->tower(); }
};

void quit_cases(bool device) {
    g_seat = device ? "device seat, quit during a call" : "host seat, quit during a call";
    auto make_loop = [&](SlowModel& sm, Gate& mem, conv::Store& store, Rec& ev, sched::HostConfig& hc) {
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        sm.bind({});
        hc.head_dev = mem.device_backed() ? 0 : -1;
        return std::make_unique<sched::HostLoop>(sm, spec, store, mem, hc, ev);
    };
    {   // quit during a prompt read: the read ends at its next chunk end, what was read is kept
        auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto sm = std::make_unique<SlowModel>(toy::make(sm::ModelConfig{}));
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = 4, sc.keep = 64;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *mem, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.rows = 2, hc.max_draft = 0, hc.chunk = 7, hc.stuck_ms = 60, hc.retry_ms = 5;
        auto loop = make_loop(*sm, *mem, store, ev, hc);
        const auto p = prompt_of(1, 40);
        sched::Submit sub;
        sub.slot = 0, sub.prompt = p, sub.max_new = 10, sub.params.greedy = true;
        std::thread t([&] { loop->run(); });
        loop->submit(std::move(sub));
        for (int i = 0; i < 5000 && !sm->entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(sm->entered.load());
        loop->quit();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        sm->release.store(true);
        t.join();
        CHECK(ev.s[0].finish == "cancel");
        CHECK(sm->prefills <= 2);
        CHECK(!ev.s[0].read.empty() && ev.s[0].read.back() <= 14 && ev.s[0].read.back() > 0);
        CHECK(ev.s[0].toks.empty());
    }
    {   // quit while several chats write: every one ends as cancelled, none goes on
        auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto sm = std::make_unique<SlowModel>(toy::make(sm::ModelConfig{}));
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = 4, sc.keep = 64;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *mem, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.rows = 3, hc.max_draft = 0, hc.chunk = 64, hc.stuck_ms = 60, hc.retry_ms = 5;
        auto loop = make_loop(*sm, *mem, store, ev, hc);
        sm->release.store(true);   // the reads run; only the first step stands still
        std::thread t([&] { loop->run(); });
        for (int s = 0; s < 3; ++s) {
            sched::Submit sub;
            sub.slot = s, sub.prompt = prompt_of(10 + s, 20), sub.max_new = 200, sub.params.greedy = true;
            loop->submit(std::move(sub));
        }
        for (int i = 0; i < 5000 && !sm->decoding.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(sm->decoding.load());
        loop->quit();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        sm->release_decode.store(true);
        t.join();
        CHECK(sm->decodes == 1);   // the step under way, then the stop: no chat writes another step
        for (int s = 0; s < 3; ++s) {
            CHECK(ev.s[s].finish == "cancel");
            const auto ref = toy::toy_greedy(prompt_of(10 + s, 20), 200);
            CHECK(ev.s[s].toks.size() < 200 && std::equal(ev.s[s].toks.begin(), ev.s[s].toks.end(), ref.begin()));
        }
    }
}

// gather_ms: a request sent once the one before it was placed is placed in the same turn.
void gather_case(bool device) {
    g_seat = device ? "device seat, requests together" : "host seat, requests together";
    for (const double ms : {0.0, 2000.0}) {
        Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.gather_ms = ms; });
        r.submit(0, prompt_of(1, 10), 5);
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            r.submit(1, prompt_of(20, 10), 5);
            if (ms > 0) r.loop->quit();   // (ends the wait for a third)
        });
        r.loop->step();
        CHECK((ms > 0) == !r.ev.s[1].mode.empty());
        t.join();
        r.run();
        CHECK(r.ev.s[1].finish == (ms > 0 ? "cancel" : "length"));
    }
}

// A beside read that lands only after `asks` questions: quit() lands while it is under way, beside a
// step still under way on its lane (LanedModel slow: decode_turn finishes only the front group a turn).
void quit_beside_read_case(bool device) {
    g_seat = device ? "device seat, quit during a beside read" : "host seat, quit during a beside read";
    Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
    LanedModel& lm = *dynamic_cast<LanedModel*>(r.model.get());
    lm.beside = true, lm.slow = true, lm.asks = 1000000, lm.gate_begin = true;
    std::thread t([&] { r.loop->run(); });
    r.submit(0, prompt_of(1, 10), 200);
    r.submit(1, prompt_of(20, 10), 200);
    for (int i = 0; i < 5000 && !lm.begin_entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(lm.begin_entered.load());   // the first step is starting; its lane stays under way (slow)
    r.submit(2, prompt_of(50, 40), 10);
    lm.gate_begin_open.store(true);
    for (int i = 0; i < 5000 && lm.reads == 0 && !lm.reading; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(lm.reading);   // the read began beside the step under way
    r.loop->quit();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    lm.asks = 0;   // let it land: the chunk end, as a client going away would see it
    t.join();
    CHECK(r.ev.s[2].finish == "cancel");
    CHECK(lm.reads == 1);   // one chunk read, then the stop: read_ended says no progress on a cancel
    CHECK(r.ev.s[0].finish == "cancel" && r.ev.s[0].toks.size() < 200);
    CHECK(r.ev.s[1].finish == "cancel" && r.ev.s[1].toks.size() < 200);
}

// The watchdog's rule: finished work and rest keep it quiet, a drive that is read holds it back, a standstill ends it.
void watchdog_rule_case() {
    g_seat = "the watchdog's rule";
    using sched::WatchdogSample;
    using V = sched::WatchdogVerdict;
    sched::WatchdogState st;
    const auto at = [&](int64_t s, uint64_t beats, bool busy, uint64_t act = 0, uint64_t d = 0, int64_t allow = 0) {
        return st.tick(WatchdogSample{s * 1000, beats, busy, act, d, allow}, 60000, 600000);
    };
    for (int s = 0; s < 300; ++s) CHECK(at(s, 7, false) == V::Keep);              // idle
    for (int s = 300; s < 600; ++s) CHECK(at(s, 7 + s / 50, true) == V::Keep);    // a slow step every 50 s
    for (int s = 600; s < 610; ++s) (void) at(s, 100, true);
    for (int s = 610; s < 660; ++s) CHECK(at(s, 100, true) == V::Keep);
    CHECK(at(660, 100, true) == V::Fire);
    st = {};
    (void) at(0, 1, true);
    int notes = 0;
    for (int s = 1; s < 600; ++s) {
        const V v = at(s, 1, true, (uint64_t) s * 100);
        CHECK(v != V::Fire);
        notes += v == V::NoteSlow;
    }
    CHECK(notes == 1);
    CHECK(at(600, 1, true, 60000) == V::Fire);
    st = {};
    (void) at(0, 1, true, 5);
    for (int s = 1; s < 60; ++s) (void) at(s, 1, true, 5, 3);   // threads in D and no byte moves: a hang
    CHECK(at(60, 1, true, 5, 3) == V::Fire);
    st = {};
    (void) at(0, 1, true);
    CHECK(at(100, 1, true, 0, 0, 102000) == V::Keep);
    CHECK(at(102, 1, true, 0, 0, 102000) == V::Fire);
    st = {};   // the machine sleeps for an hour in the middle of a step: that hour does not count
    for (int s = 1000; s < 1030; ++s) CHECK(at(s, 1, true, 0, 0, 1080000) == V::Keep);
    for (int s = 4630; s < 4679; ++s) CHECK(at(s, 1, true, 0, 0, 1080000) == V::Keep);
    CHECK(at(4681, 1, true, 0, 0, 1080000) == V::Fire);
}

// A step, or a read beside steps, that never lands: run() reports it.  Slow work and rest do not.
void watchdog_case(bool device) {
    g_seat = device ? "device seat, a standstill" : "host seat, a standstill";
    enum { step_stands, read_stands, all_well };
    for (const int kind : {step_stands, read_stands, all_well}) {
        std::atomic<int> fired{0};
        std::atomic<bool> open{false};
        std::function<void()> on_stall = [&] { ++fired, open.store(true); };
        Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
            hc.decode_share = 1, hc.watchdog_ms = 500, hc.on_stall = on_stall;
        }, 2);
        LanedModel& lm = *dynamic_cast<LanedModel*>(r.model.get());
        lm.stand = &open;
        lm.stand_step = kind == step_stands ? 3 : -1;
        lm.beside = kind != step_stands, lm.stand_read = kind == read_stands;
        std::thread t([&] { r.loop->run(); });
        r.submit(0, prompt_of(1, 10), kind == read_stands ? 5 : 40);
        r.submit(1, prompt_of(20, 40), 5);
        r.submit(2, prompt_of(50, 40), 5);
        if (kind == all_well) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // the answers, then rest past the limit
            CHECK(fired.load() == 0);
        } else {
            for (int i = 0; i < 10000 && !fired.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(fired.load() == 1);
        }
        open.store(true);
        for (int i = 0; i < 5000 && !r.loop->idle(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        r.loop->quit();
        t.join();
        CHECK(r.ev.s[0].finish == "length");
    }
}

// Long prompts that arrive together: the first is read alone and answers first, a prompt under half its length goes before it.
void lone_read_case(bool device) {
    g_seat = device ? "device seat, one long read first" : "host seat, one long read first";
    for (const bool shorter : {false, true}) {
        LanedModel::next_together = 4;
        Rig r(device, 4, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_alone_over = 100; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = m.yields = true;
        r.submit(0, prompt_of(1, 800), 5);
        r.loop->step();
        r.submit(1, prompt_of(2, 800), 5);
        r.submit(2, prompt_of(3, shorter ? 300 : 800), 5);
        while (r.ev.s[0].toks.empty() && r.ev.s[1].toks.empty() && r.ev.s[2].toks.empty()) r.loop->step();
        CHECK(!r.ev.s[shorter ? 2 : 0].toks.empty() && r.ev.s[1].read.empty());
        CHECK(m.shared_reads == 0);
        r.run();
        CHECK(m.shared_reads > 0 && m.wrong == 0);
        for (int i = 0; i < 3; ++i)
            CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(1 + i, i == 2 && shorter ? 300 : 800), 5));
    }
}

// Chats that come together with the same text and no system message: it is read once, whatever each asks after it.
void shared_text_case(bool device) {
    g_seat = device ? "device seat, one text for three chats" : "host seat, one text for three chats";
    for (const int late : {0, 2}) {   // the others come at once, or while the first is being read
        LanedModel::next_together = 4;
        Rig r(device, 4, 0, 8, 64, "", 100, -1, toy::kContext, nullptr, 64,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_alone_over = 100; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = m.yields = true;
        const std::vector<int32_t> text = prompt_of(1, 600);
        std::vector<int32_t> p[4];
        for (int i = 0; i < 3; ++i) {
            p[i] = text;
            const std::vector<int32_t> own = prompt_of(5 + i, 40);
            p[i].insert(p[i].end(), own.begin(), own.end());
        }
        p[3] = prompt_of(9, 300);   // (another text)
        r.submit(0, p[0], 6);
        for (int i = 0; i < late; ++i) r.loop->step();
        for (int i = 1; i < 4; ++i) r.submit(i, p[i], 6);
        r.run();
        for (int i = 0; i < 4; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(p[i], 6));
        CHECK(m.wrong == 0 && r.store->stats().roots == 1 && r.store->stats().root_uses == 2);
        CHECK(r.loop->stats().prefill_tokens < 600 + 4 * 45 + 300);
    }
}

// A read that is the only work goes on in one long call; with another chat about, the calls are short ones.
void lone_call_case(bool device) {
    g_seat = device ? "device seat, a lone read's call" : "host seat, a lone read's call";
    uint64_t calls[2];
    for (const bool other : {false, true}) {
        Rig r(device, 4, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.lone_chunk = 4096; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = m.yields = true;
        if (other) r.submit(1, prompt_of(2, 800), 5);
        r.submit(0, prompt_of(1, 800), 5);
        r.run();
        calls[other] = r.loop->stats().prefill_calls;
        CHECK(m.wrong == 0 && r.ev.s[0].toks == toy::toy_greedy(prompt_of(1, 800), 5));
    }
    std::printf("lone read: %d calls, with another chat about %d\n", (int) calls[0], (int) calls[1]);
    CHECK(calls[0] <= 2 && calls[1] >= 6);
}

// The points a lone call's cards copy on the way are those of the short calls; a cut or failed call leaves no half one.
void lone_points_case() {
    g_seat = "a lone read's restore points";
    std::map<int64_t, std::vector<std::vector<uint8_t>>> want;
    int64_t reused = 0;
    enum { kShort, kLone, kCut, kFails, kNoRam };
    for (const int how : {kShort, kLone, kCut, kFails, kNoRam}) {
        Rig r(false, 4, 0, 8, 64, "", 100, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.lone_chunk = how == kShort ? 0 : 4096, sc.point_every = 1, sc.part_dev = {0, 0, 1, -1};
            if (how == kNoRam) sc.keep_bytes = 1 << 20, sc.host_free = [] { return (uint64_t) 8; };
        }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.yields = true, m.piece = 100, m.cut = how == kCut || how == kFails ? 600 : 0, m.cut_fails = how == kFails;
        std::vector<int32_t> p = prompt_of(1, 800);
        r.submit(0, p, 5);
        r.run();
        if (how == kFails) {
            CHECK(!r.ev.s[0].error.empty());
            for (const conv::Record* x : r.store->records()) CHECK(x->points.empty());
            continue;
        }
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5));
        int same = 0;
        for (const conv::Point& q : r.store->records().at(0)->points) {
            CHECK(q.fixed.size() == 4 && !q.fixed[1].empty() && !q.fixed[2].empty() && !q.fixed[3].empty());
            if (how == kShort) want[q.pos] = q.fixed;
            else if (how != kNoRam && want.count(q.pos) && ++same) CHECK(q.fixed == want[q.pos]);
        }
        std::printf("lone read's points, way %d: %d, %d as the short calls'\n", how, (int) r.store->records().at(0)->points.size(), same);
        if (how == kLone || how == kCut) CHECK(same >= 2);
        for (size_t i = 500; i < p.size(); ++i) p[i] = (p[i] + 1) % toy::kVocab;
        r.ev.s[0] = {};
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5) && r.ev.s[0].reused <= 500);
        if (how == kShort) reused = r.ev.s[0].reused;
        CHECK(reused > 0 && (how == kNoRam ? r.ev.s[0].reused < reused : r.ev.s[0].reused == reused));
    }
}

// An answer ends beside another: the hook runs once, never while a chat opens or is read.
void ended_case(bool device) {
    g_seat = device ? "device seat, an answer ends beside others" : "host seat, an answer ends beside others";
    int at = 0, bad = 0;
    std::function<bool()> reading;
    Rig r(device, 3, 0, 8, 64, "", 50, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
        hc.ended_every_s = 0, hc.beside_ms = 0;
        hc.on_ended = [&] { ++at, bad += reading && reading(); };
    });
    reading = [&] { return r.ev.s.count(2) > 0 && r.ev.s[2].toks.empty(); };
    r.submit(0, prompt_of(1, 5), 300);
    r.submit(1, prompt_of(2, 5), 4);
    while (r.ev.s[1].finish.empty()) r.loop->step();
    r.submit(2, prompt_of(3, 900), 4);
    r.run();
    CHECK(at >= 1 && at <= 2 && bad == 0);
}

// Two groups of reads whose calls outlast the starve limit: the second gets a part, then the first ends.
void starved_group_case(bool device) {
    g_seat = device ? "device seat, two groups of reads" : "host seat, two groups of reads";
    LanedModel::next_together = 2;
    Rig r(device, 5, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_starve_s = 0.3, hc.read_turn = 50; }, 2);
    LanedModel::next_together = 1;
    LanedModel& m = static_cast<LanedModel&>(*r.model);
    m.beside = true;
    r.submit(0, prompt_of(9, 5), 900);
    while (r.ev.s[0].toks.empty()) r.loop->step();
    std::atomic<bool> go{false};
    m.stand = &go, m.stand_read = true;
    for (int i = 1; i <= 4; ++i) r.submit(i, prompt_of(i, 300), 5);
    while (m.shared_reads == 0) r.loop->step();
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    go.store(true);
    r.run();
    std::vector<int> late;
    for (int i = 1; i <= 4; ++i) {
        CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(i, 300), 5));
        if (r.ev.s[i].read.front() == 50) late.push_back(i);
        else CHECK(r.ev.s[i].read.front() == 200);
    }
    CHECK((late == std::vector<int>{3, 4}) && m.wrong == 0);
}

// ... but a first group with only a few tokens left ends before the starved second.
void starved_last_piece_case(bool device) {
    g_seat = device ? "device seat, a read's last piece" : "host seat, a read's last piece";
    LanedModel::next_together = 2;
    Rig r(device, 5, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_starve_s = 0.3, hc.read_turn = 50; }, 2);
    LanedModel::next_together = 1;
    LanedModel& m = static_cast<LanedModel&>(*r.model);
    m.beside = true;
    r.submit(0, prompt_of(9, 5), 900);
    while (r.ev.s[0].toks.empty()) r.loop->step();
    std::atomic<bool> go{false};
    m.stand = &go, m.stand_read = true;
    for (int i = 1; i <= 4; ++i) r.submit(i, prompt_of(i, i <= 2 ? 206 : 300), 5);
    while (m.shared_reads == 0) r.loop->step();
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    go.store(true);
    while (r.ev.s[1].toks.empty() || r.ev.s[2].toks.empty()) r.loop->step();
    CHECK(r.ev.s[3].toks.empty() && r.ev.s[4].toks.empty() && r.ev.s[3].read.empty() && r.ev.s[4].read.empty());
    r.run();
    for (int i = 1; i <= 4; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(i, i <= 2 ? 206 : 300), 5));
    CHECK(m.wrong == 0);
}

// A chat opened beside a read and an answer, the idle chats parked for it: nothing is freed while a graph on the card can
// need this thread.  With room on the card the idle chat's memory changes hands; without, the model lands its work first.
void quiet_memory_case(bool device) {
    g_seat = device ? "device seat, no free beside a read" : "host seat, no free beside a read";
    const auto p1 = prompt_of(1, 5), p2 = prompt_of(2, 140), p3 = prompt_of(3, 6), p4 = prompt_of(4, 120);
    for (const bool other_size : {false, true}) {
        Rig r(device, 4, 0, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true, m.asks = 40;
        r.mem->waits = [&] { return m.waits(); };
        r.submit(2, other_size ? p4 : p3, 2);   // ends, and stays on the card
        r.run();
        r.submit(0, p1, 200);
        while (r.ev.s[0].toks.empty()) r.loop->step();
        r.submit(1, p2, 8);
        while (!m.reading) r.loop->step();
        r.mem->cap = r.mem->card;
        const uint64_t parks = r.store->stats().parks;
        const int frees = r.mem->frees, lands = m.lands;
        r.submit(3, prompt_of(5, 6), 3);
        for (int i = 0; i < 20000 && r.ev.s[3].toks.empty(); ++i) r.loop->step();
        CHECK(!r.ev.s[3].toks.empty());
        CHECK(r.store->stats().parks > parks);
        if (other_size) CHECK(m.lands > lands && r.mem->frees > frees);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.mem->hangs == 0 && m.wrong == 0);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 200) && r.ev.s[1].toks == toy::toy_greedy(p2, 8));
        CHECK(r.ev.s[3].toks == toy::toy_greedy(prompt_of(5, 6), 3));
    }
    {   // the memory itself: kept, taken again zeroed, given back at the quiet moment or for a need
        auto g = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        bool busy = false, can = false;
        mem::QuietMemory q(*g);
        q.under_way = [&] { return busy; };
        q.land = [&] { return can; };
        char* a = static_cast<char*>(q.alloc(0, 4096));
        const std::vector<char> ones(4096, 1);
        std::vector<char> got(4096, 1);
        CHECK(a && q.copy(a, 0, ones.data(), -1, 4096));
        busy = true;
        q.release(a, 0);
        CHECK(g->frees == 0 && q.holds(0, 4096) && !q.holds(0, 2048));
        CHECK(q.freed(0) == 4096 && q.freed(-1) == 0);
        CHECK(q.alloc(0, 4096) == a && q.copy(got.data(), -1, a, 0, 4096) && got == std::vector<char>(4096, 0));
        q.release(a, 0);
        g->cap = g->card;
        CHECK(q.alloc(0, 2048) == nullptr && g->frees == 0);
        can = true;
        void* b = q.alloc(0, 2048);
        CHECK(b != nullptr && g->frees == 1);
        q.release(b, 0);
        q.bound(4096);
        CHECK(g->frees == 1 && q.holds(0, 2048));
        g->cap = SIZE_MAX;
        q.release(q.alloc(0, 4096), 0);
        q.bound(4096);   // (more than that is kept: it lands and goes back)
        CHECK(g->frees == 3 && !q.holds(0, 4096) && g->card == 0);
        q.release(q.alloc(0, 2048), 0);
        busy = false;
        q.let_go();
        CHECK(g->frees == 4 && g->card == 0);
    }
}

// A model whose prefill works in pieces and checks the host's stop flag between them (NemoChonk's passes):
// quit() during the first piece ends the read after that piece, with what was written kept.
struct PieceModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    std::atomic<bool> entered{false}, release{false};
    const std::atomic<bool>* stop_flag = nullptr;
    int pieces = 0;
    explicit PieceModel(std::unique_ptr<sm::Model> inner) : m(std::move(inner)) {}
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_flag = flag; }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        constexpr int64_t piece = 7;
        for (int64_t at = 0; at < (int64_t) c.size(); at += piece) {
            if (pieces == 0) {
                entered.store(true);
                for (int i = 0; i < 5000 && !release.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const int64_t n = std::min<int64_t>(piece, (int64_t) c.size() - at);
            sm::SeqView sv = r;
            sv.pos = r.pos + at;
            if (const sm::Status st = m->prefill(sv, c.subspan((size_t) at, (size_t) n), x); !st.ok) return st;
            ++pieces;
            if (stop_flag && stop_flag->load() && at + n < (int64_t) c.size())
                return sm::Status{true, "", true, at + n};
        }
        return {};
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return m->decode(s, o); }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    sm::vision::Tower* tower() override { return m->tower(); }
};

// Where the loop says a call's logits window lies: the memory it was allocated in, not the seat's (a family whose head
// writes to host memory, Placement::logits_dev -1, runs on a device build too).
struct WhereModel final : sm::Model {
    std::unique_ptr<sm::Model> m = toy::make(sm::ModelConfig{});
    std::set<saguaro::sample::Where> read, step;
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        if (x.logits) read.insert(x.logits->where);
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return step.insert(o.logits.where), m->decode(s, o); }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
};

void window_where_case(bool device, bool host_window) {
    g_seat = device ? "device seat, the logits window's memory" : "host seat, the logits window's memory";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    WhereModel model;
    model.bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 16, hc.stuck_ms = 60, hc.retry_ms = 5;
    const bool on_card = mem->device_backed() && !host_window;
    hc.head_dev = on_card ? 0 : -1;
    sched::HostLoop loop(model, spec, store, *mem, hc, ev);
    sched::Submit sub;
    sub.slot = 0, sub.prompt = prompt_of(1, 40), sub.max_new = 5, sub.params.greedy = true;
    loop.submit(std::move(sub));
    for (int i = 0; i < 100000 && !loop.idle(); ++i)
        if (!loop.step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    using saguaro::sample::Where;
    const std::set<Where> want{on_card ? Where::kDevice : Where::kHost};
    CHECK(ev.s[0].finish == "length" && model.read == want && model.step == want);
}

void quit_between_pieces_case(bool device) {
    g_seat = device ? "device seat, quit between read pieces" : "host seat, quit between read pieces";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    auto sm = std::make_unique<PieceModel>(toy::make(sm::ModelConfig{}));
    sm->bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 28, hc.stuck_ms = 60, hc.retry_ms = 5;
    hc.head_dev = mem->device_backed() ? 0 : -1;
    auto loop = std::make_unique<sched::HostLoop>(*sm, spec, store, *mem, hc, ev);
    const auto p = prompt_of(1, 40);
    sched::Submit sub;
    sub.slot = 0, sub.prompt = p, sub.max_new = 10, sub.params.greedy = true;
    std::thread t([&] { loop->run(); });
    loop->submit(std::move(sub));
    for (int i = 0; i < 5000 && !sm->entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(sm->entered.load());
    loop->quit();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    sm->release.store(true);
    t.join();
    CHECK(ev.s[0].finish == "cancel");
    CHECK(sm->pieces == 1);
    CHECK(ev.s[0].toks.empty());
    // what the piece wrote stands: the same prompt on a fresh loop reuses it
    auto sm2 = std::make_unique<PieceModel>(toy::make(sm::ModelConfig{}));
    sm2->bind({});
    Rec ev2;
    auto loop2 = std::make_unique<sched::HostLoop>(*sm2, spec, store, *mem, hc, ev2);
    sched::Submit sub2;
    sub2.slot = 0, sub2.prompt = p, sub2.max_new = 5, sub2.params.greedy = true;
    loop2->submit(std::move(sub2));
    sm2->release.store(true);   // (no stop this time: the read runs to its end)
    for (int i = 0; i < 100000 && !loop2->idle(); ++i)
        if (!loop2->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    CHECK(ev2.s[0].finish == "length");
    CHECK(ev2.s[0].reused == 7);   // the one piece the stop kept
}

// A chat cancelled inside a read call ends it at the family's next piece; what it read stands, and the next chat's read
// runs to its end.
void cancel_between_pieces_case(bool device) {
    g_seat = device ? "device seat, cancel between read pieces" : "host seat, cancel between read pieces";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    PieceModel model(toy::make(sm::ModelConfig{}));
    model.bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 28, hc.stuck_ms = 60, hc.retry_ms = 5;
    hc.head_dev = mem->device_backed() ? 0 : -1;
    sched::HostLoop loop(model, spec, store, *mem, hc, ev);
    auto ask = [&](int slot, int seed) {
        sched::Submit s;
        s.slot = slot, s.prompt = prompt_of(seed, 40), s.max_new = 5, s.params.greedy = true;
        loop.submit(std::move(s));
    };
    std::thread t([&] { loop.run(); });
    ask(0, 1);
    for (int i = 0; i < 5000 && !model.entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(model.entered.load());
    loop.cancel(3);   // (another slot's: nothing stops)
    CHECK(!model.stop_flag->load());
    loop.cancel(0);
    CHECK(model.stop_flag->load());
    ask(1, 2);
    ask(2, 1);   // (the first chat's prompt again)
    model.release.store(true);
    for (int i = 0; i < 5000 && !loop.idle(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    loop.quit();
    t.join();
    CHECK(ev.s[0].finish == "cancel" && ev.s[0].toks.empty());
    CHECK(ev.s[1].finish == "length" && ev.s[1].toks.size() == 5);
    CHECK(ev.s[2].finish == "length" && ev.s[2].reused == 7);   // (the one piece the cancel kept)
}

// ---- logprobs (host-logprobs-142): every written token's row -------------------------------------------------

// The row the loop owes for a written token: the toy's own logits at the toy's state after every token before
// it, the request's penalties over the last `last_n` of those, then the plain log-softmax in double - the
// test's own arithmetic, as runtime/sample/tests/sample_logprobs_test.cpp's (a positive logit divided by the
// repeat penalty, a non-positive one multiplied, frequency per count, presence once).  Drafting changes no
// token and no row: a written token's row is always the row of the state after every token before it, over the
// window of the last `last_n` of those - so the oracle needs no step simulation, drafted tokens included.
struct LpOracle {
    std::vector<int32_t> hist;   // the prompt and every token written so far
    uint64_t h = 0;              // the toy's state after `hist`
    int last_n = 0, k = 20;
    float rep = 1.0f, freq = 0.0f, pres = 0.0f;
    void seed(const std::vector<int32_t>& prompt, int last_n_, float rep_, float freq_, float pres_) {
        hist = prompt;
        last_n = last_n_, rep = rep_, freq = freq_, pres = pres_;
        for (int32_t t : prompt) h = toy::mix(h, t);
    }
    // the token the request's greedy pick writes next and the row it owes for it (nothing mutated)
    std::pair<int32_t, saguaro::sample::LogprobRow> next() const {
        std::vector<float> row((size_t) toy::kVocab);
        toy::write_logits(row.data(), h);
        std::vector<float> sc((size_t) toy::kVocab);
        const int n = std::min(last_n, (int) hist.size());
        float mx = -INFINITY;
        for (int v = 0; v < toy::kVocab; ++v) {
            int c = 0;
            for (int j = (int) hist.size() - n; j < (int) hist.size(); ++j) c += hist[j] == v;
            float x = row[v];
            if (c > 0) {
                x = x <= 0.0f ? x * rep : x / rep;
                x -= (float) c * freq + pres;
            }
            sc[v] = x;
            if (x > mx) mx = x;
        }
        double s = 0.0;
        for (float x : sc)
            if (x > -INFINITY) s += std::exp((double) x - (double) mx);
        const double lse = (double) mx + std::log(s);
        int32_t pick = 0;
        for (int v = 1; v < toy::kVocab; ++v)
            if (sc[v] > sc[pick]) pick = v;   // (strict >: the lower id on a tie, as the greedy kernel's)
        saguaro::sample::LogprobRow r;
        r.id = pick;
        r.lp = (float) ((double) sc[pick] - lse);
        std::vector<int> ord((size_t) toy::kVocab);
        for (int v = 0; v < toy::kVocab; ++v) ord[v] = v;
        const int kk = std::min(k, toy::kVocab);
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int a, int b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
        r.n = kk;
        for (int j = 0; j < kk; ++j) {
            r.top[j] = ord[j];
            r.top_lp[j] = (float) ((double) sc[ord[j]] - lse);
        }
        return {pick, r};
    }
    void advance(int32_t tok) { hist.push_back(tok), h = toy::mix(h, tok); }
};

bool lp_near(double a, double b) { return std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(b)); }

// One run's rows against the oracle, token by token: every written token its row (none missing, none extra),
// its id, its own logprob and its alternatives' ids and logprobs - and, when asked, the loop's own pick
void lp_check(const Rec::S& s_, const std::vector<int32_t>& toks, LpOracle& o, bool check_picks) {
    CHECK(s_.lps.size() == toks.size());
    const size_t n = std::min(toks.size(), s_.lps.size());
    for (size_t j = 0; j < n; ++j) {
        const auto [pick, want] = o.next();
        if (check_picks) CHECK(toks[j] == pick);
        const auto& got = s_.lps[j];
        CHECK(got.id == toks[j]);
        CHECK(got.n == want.n);
        CHECK(lp_near(got.lp, want.lp));
        for (int i = 0; i < got.n && i < want.n; ++i) {
            CHECK(got.top[i] == want.top[i]);
            CHECK(lp_near(got.top_lp[i], want.top_lp[i]));
        }
        o.advance(toks[j]);
    }
}

void lp_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), logprobs" : "host seat, logprobs";
    {   // greedy, no penalties: the tokens are the reference's and every written token's row is the row of the
        // state after every token before it - for k of 0 (the token's logprob alone), 1, 3, 20 and 25 (clamped)
        for (const int k : {0, 1, 3, 20, 25}) {
            Rig r(device, 2, 0, 4, 64, "", 7);
            const std::vector<int32_t> p = prompt_of(11, 23);
            r.submit(0, p, 30, -1, 0, 0, k);
            r.run();
            CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 30));
            LpOracle o;
            o.seed(p, 0, 1.0f, 0.0f, 0.0f);
            o.k = std::min(k, saguaro::sample::kTopLogprobs);
            lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
        }
    }
    {   // drafted: the tokens drafted and accepted get their rows too (drafting changes no token and no row)
        Rig r(device, 2, 3, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(12, 25);
        r.submit(0, p, 60, -1, 0, 0, 3);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 60));
        CHECK(r.ev.s[0].accepted > 0 && r.ev.s[0].accepted < r.ev.s[0].offered);
        LpOracle o;
        o.seed(p, 0, 1.0f, 0.0f, 0.0f);
        o.k = 3;
        lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
    }
    std::vector<int32_t> pen_toks;
    {   // the request's penalties over the cell's window: the row follows the window the pick over that cell
        // used - here the last 4 of the tokens before each, repeat 1.3, frequency 0.2, presence 0.1
        Rig r(device, 2, 0, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(14, 19);
        r.submit(0, p, 40, -1, 0, 0, 3, 4, 1.3f, 0.2f, 0.1f);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        pen_toks = r.ev.s[0].toks;
        LpOracle o;
        o.seed(p, 4, 1.3f, 0.2f, 0.1f);
        o.k = 3;
        lp_check(r.ev.s[0], pen_toks, o, true);
    }
    {   // the same request drafted: drafting changes no token and no row - the rows are the plain run's, each
        // cell's over the window of the tokens before it (the row-t index within the step)
        Rig r(device, 2, 3, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(14, 19);
        r.submit(0, p, 40, -1, 0, 0, 3, 4, 1.3f, 0.2f, 0.1f);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == pen_toks);
        LpOracle o;
        o.seed(p, 4, 1.3f, 0.2f, 0.1f);
        o.k = 3;
        lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
    }
    {   // a stop token: it is written, so it gets its row too, and the answer ends "stop"
        Rig r(device, 2, 0, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(13, 17);
        const auto ref = toy::toy_greedy(p, 30);
        const int32_t st = ref[7];
        size_t e = 0;
        while (e < ref.size() && ref[e] != st) ++e;
        CHECK(e < ref.size());
        const std::vector<int32_t> want(ref.begin(), ref.begin() + (long) e + 1);
        r.submit(0, p, 30, st, 0, 0, 5);
        r.run();
        CHECK(r.ev.s[0].finish == "stop" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == want);
        LpOracle o;
        o.seed(p, 0, 1.0f, 0.0f, 0.0f);
        o.k = 5;
        lp_check(r.ev.s[0], want, o, true);
    }
    {   // not asked: no rows at all and the answer as before - no cost when the request does not ask
        Rig r(device, 2, 2, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(15, 21);
        r.submit(0, p, 25);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].toks == toy::toy_greedy(p, 25) && r.ev.s[0].lps.empty());
    }
}

// shared-openings-gl-142: a named cut inside the first user message is a shared opening, behind
// HostConfig::root_doc (off by default).  The cut is named by the request (Submit::root_doc), checked by
// conv::root_cut, and then the ordinary root path takes it: the first chat reads the document and saves
// the state at the cut, later chats mount it, and the answers are the toy model's either way.
void root_doc_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a named document cut" : "host seat, a named document cut";
    const int32_t T = 250;
    auto low = [](std::vector<int32_t> p) {
        for (int32_t& t : p) t %= 240;
        return p;
    };
    const auto sys = cat({T, 1}, low(prompt_of(20, 40)));        // 42 tokens: the leading run
    const auto doc = low(prompt_of(50, 40));                    // 40 tokens: the shared document
    const auto tail = std::vector<int32_t>{T, 3};
    auto chat = [&](int user) {   // the document is the first user turn's opening, before its question
        return cat(cat(cat(sys, cat({T, 2}, doc)), low(prompt_of(user, 15))), tail);
    };
    const int64_t k = (int64_t) sys.size() + 2 + (int64_t) doc.size();   // 84: the document's end
    auto rig_on = [&](int rows, int64_t root_min = 32, std::string dir = "", int resident = 4, int keep = 64) {
        return std::make_unique<Rig>(device, rows, 3, resident, keep, dir, 7, T, toy::kContext, nullptr, root_min,
                                      [](conv::StoreConfig&, sched::HostConfig& hc) { hc.root_doc = true; });
    };
    const auto a = chat(21), b = chat(22), c = chat(23);
    {   // conv::root_cut's checks, on the prompt shape above (last turn boundary at 99)
        CHECK(conv::root_cut(a, T, 32, k) == k);
        CHECK(conv::root_cut(a, T, 32, k + 1) == k + 1);
        CHECK(conv::root_cut(a, T, 100, k) == -1);   // below root_min
        CHECK(conv::root_cut(a, T, 32, (int64_t) sys.size()) == -1);   // at the leading run's end, not past it
        CHECK(conv::root_cut(a, T, 32, 99) == -1);   // at the last turn boundary
        CHECK(conv::root_cut(a, T, 32, 100) == -1);  // past the last turn boundary
        CHECK(conv::root_cut(std::vector<int32_t>{1, 2, 3}, T, 1, 2) == -1);   // no turn token
        CHECK(conv::root_cut(a, -1, 32, k) == -1);
    }
    {   // same opening, different endings: chat 1 reads it, chat 2 and a third take the cut
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->ev.s[0].toks == toy::toy_greedy(a, 12));
        CHECK(r->store->stats().roots == 1 && r->store->stats().root_uses == 0);
        const uint64_t read_before = r->loop->stats().prefill_tokens;
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->loop->stats().prefill_tokens - read_before == b.size() - (size_t) k);
        r->submit(2, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[2].reused == k && r->ev.s[2].toks == toy::toy_greedy(c, 12));
        CHECK(r->store->stats().roots == 1 && r->store->stats().root_uses == 2);
        // an opening that differs in the document's last token shares nothing
        auto diff = doc;
        diff.back() = (diff.back() + 1) % 240;
        const auto d = cat(cat(cat(sys, cat({T, 2}, diff)), low(prompt_of(21, 15))), tail);
        r->submit(3, d, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == 0 && r->ev.s[3].toks == toy::toy_greedy(d, 12));
        CHECK(r->store->stats().roots == 2 && r->store->stats().root_uses == 2);
        // another document entirely: its own root, not the first one's
        const auto other = cat(cat(cat(sys, cat({T, 2}, low(prompt_of(51, 40)))), low(prompt_of(21, 15))), tail);
        r->submit(4, other, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[4].reused == 0 && r->ev.s[4].toks == toy::toy_greedy(other, 12));
        CHECK(r->store->stats().roots == 3);
    }
    {   // the switch off: the named cut is ignored, today's system opening (42) stands
        Rig r(device, 2, 3, 4, 64, "", 7, T, toy::kContext, nullptr, 32);
        r.submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r.run();
        CHECK(r.store->stats().roots == 1);
        r.submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) sys.size() && r.ev.s[1].toks == toy::toy_greedy(b, 12));
    }
    {   // a cut below root_min, or at the last turn boundary: ignored, the scan stands (42, or none)
        auto r = rig_on(2, 100);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->store->stats().roots == 0 && r->ev.s[0].toks == toy::toy_greedy(a, 12));
        auto q = rig_on(2);
        q->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, 99);
        q->run();
        q->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, 99);
        q->run();
        CHECK(q->ev.s[1].reused == (int64_t) sys.size() && q->ev.s[1].toks == toy::toy_greedy(b, 12));
    }
    {   // donor gone first (and parked past the resident count): the sharer and a third still take the cut
        auto r = rig_on(2, 32, "", /*resident=*/1);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->store->stats().parks >= 1);   // giving memory back: resident 1 parks the idle one
        const auto next = cat(cat(b, r->ev.s[1].toks), {T, 2, 5, T, 3});   // the sharer goes on from its own state
        r->submit(2, next, 12);
        r->run();
        CHECK(r->ev.s[2].reused > k && r->ev.s[2].toks == toy::toy_greedy(next, 12));
        for (conv::Record* x : r->store->records())   // donor and sharer both gone
            if (!x->root) r->store->drop(*x);
        r->submit(3, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == k && r->ev.s[3].toks == toy::toy_greedy(c, 12));
    }
    {   // sharer gone first: the donor's state is untouched and goes on; then the root outlives both
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k);
        for (conv::Record* x : r->store->records())   // the sharer's record only
            if (!x->root && x->fed.size() >= b.size() && std::equal(x->fed.begin(), x->fed.begin() + (std::ptrdiff_t) b.size(), b.begin()))
                r->store->drop(*x);
        const auto next = cat(cat(a, r->ev.s[0].toks), {T, 2, 5, T, 3});
        r->submit(2, next, 12);
        r->run();
        CHECK(r->ev.s[2].reused > k && r->ev.s[2].toks == toy::toy_greedy(next, 12));
        for (conv::Record* x : r->store->records())
            if (!x->root) r->store->drop(*x);
        r->submit(3, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == k && r->ev.s[3].toks == toy::toy_greedy(c, 12));
    }
    {   // the first chat saved meanwhile: a restart takes the cut from its file
        const std::string dir = (std::filesystem::temp_directory_path() /
                                  ("host_loop_test-rootdoc-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        {
            auto r = rig_on(1, 32, dir);
            r->submit(0, a, 6, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
            r->run();
            r->store->save_all();
        }
        auto r = rig_on(1, 32, dir);
        r->submit(0, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == k && r->ev.s[0].toks == toy::toy_greedy(b, 12));
        r->store->save_all();   // both saved now
        std::filesystem::remove_all(dir);
    }
    {   // too little memory for the copy: the chat reads as today, and the cut is not re-tried
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->store->stats().roots == 1);
        // room for the new record's four first allocations (16 cells + its fixed parts), then none:
        // the mount's growth to 128 cells refuses, parking the donor frees room but the retry refuses too,
        // and the first read chunk (11 cells) fits
        r->mem->alloc_budget = 4;
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        for (int i = 0; i < 100 && r->ev.s[1].read.empty(); ++i) r->loop->step();
        CHECK(!r->ev.s[1].read.empty() && r->ev.s[1].toks.empty());   // read as today, past the failed copy
        r->mem->alloc_budget = -1;
        r->run();
        CHECK(r->ev.s[1].reused == 0 && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->store->stats().root_uses == 0 && r->store->stats().roots == 1);
        r->mem->bad_copies = 1;   // the copy itself fails: read anew again
        r->submit(2, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[2].reused == 0 && r->ev.s[2].toks == toy::toy_greedy(c, 12) && r->ev.s[2].error.empty());
    }
    {   // two chats at once with the same named cut: the document is read once
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->ev.s[1].reused == k);
        CHECK(r->ev.s[0].toks == toy::toy_greedy(a, 12) && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->loop->stats().prefill_tokens == a.size() + b.size() - (size_t) k);
    }
}

// SAGUARO_HOST_GIVEWAY_TABLE (ref/ELASTIC-HOST-PLAN.md 5.1, host-giveway-142 step 3): the card budget asks the
// compiled give-way table's order (config::kGiveWayOrder) instead of the single give_way at the cache's floor.  A
// fake family records the rank sequence the walk asks: enough at the first rank, all ranks needed, nothing gives
// (the request waits as today - the walk adds no new end), and a chat that is being saved (rank 1 never touches
// it - its memory is lent to the writer, LIFE-11).
namespace {

// The fake family: per-rank pools it gives from, recording every ask (rank, want) in the walk's order.
struct GwFamily {
    std::vector<std::pair<int, uint64_t>> order;   // (rank, want) asked, in order
    std::map<int, uint64_t> pool, given;           // rank -> bytes it can give / has given
    uint64_t give(int rank, uint64_t want) {
        order.push_back({rank, want});
        uint64_t left = 0;
        if (auto it = pool.find(rank); it != pool.end()) left = it->second - given[rank];
        uint64_t n = want < left ? want : left;
        given[rank] += n;
        return n;
    }
};

// Wire a recording table walk into a CardBudget (host_main's wiring, over the fake family): ranks 1, 5 and 7,
// each recording its ask.  The lambdas outlive the call, so they capture only `fam` (the owner is copied in).
void wire_giveway(app::CardBudget& cards, GwFamily& fam) {
    cards.table = true;
    cards.sources.push_back({app::give_way_rank("saved_ram_copies"), "saved copies", false,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(1, w); }});
    cards.sources.push_back({app::give_way_rank("expert_ram_tier"), "expert RAM tier", false,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(5, w); }});
    cards.sources.push_back({app::give_way_rank("expert_vram_cache"), cards.name, true,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(7, w); }});
}

}  // namespace

void giveway_table_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), give-way table" : "host seat, give-way table";
    using GWOrder = std::vector<std::pair<int, uint64_t>>;
    app::CacheFit f;
    f.slots = {10};
    f.floor = {4};
    f.slot_bytes = {100};   // room = (10 - 4) x 100 = 600; whole slots of 100

    {   // enough at the first rank: rank 1 (saved RAM copies) covers the want, the walk stops there
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[1] = 1000;   // rank 1 gives plenty; ranks 5/7 have nothing
        wire_giveway(b, fam);
        // shortfall: used 1000 + 300 over state 1000 -> want 300
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 300);
        CHECK((fam.order == GWOrder{{1, 300}}));                       // (only rank 1 asked)
        CHECK(b.given[0] == 0 && b.state[0] == 1000);                  // (a RAM rank's give is not booked)
        CHECK(b.floor_hits == 0);
    }
    {   // all ranks needed: rank 1 and 5 give part, the cache (rank 7) the rest, in the table's order
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[1] = 100;
        fam.pool[5] = 100;
        fam.pool[7] = 1000;
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 300);
        CHECK((fam.order == GWOrder{{1, 300}, {5, 200}, {7, 100}}));   // (asked 1, then 5, then 7)
        CHECK(b.given[0] == 100 && b.state[0] == 1100);                // (only the cache rank's give is booked)
    }
    {   // nothing gives: every rank asked in order, all give nothing, make_room returns 0 - the request then waits
        // or is refused exactly as the single path's 0 does (wait_shortfall_cases, the alone-and-nothing case)
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;   // (no pools: nothing gives)
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 0);
        CHECK((fam.order == GWOrder{{1, 300}, {5, 300}, {7, 300}}));   // (every rank asked, in order)
        CHECK(b.given[0] == 0 && !b.gave[0]);
    }
    {   // the cache rank is still floor-capped in the walk (G3): a want past the room gives only down to it
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[7] = 100000;   // (the cache would give plenty, but the floor caps it)
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 5000, false, 42);   // (want 5000 > room 600)
        CHECK(got == 600);
        CHECK(b.floor_hits == 1 && b.given[0] == 600);
    }

    if (device) {   // (the budget path is the card's: a host seat never calls make_room)
        // nothing gives through the real Store's path: the answer ends as it does today, the walk ran
        struct Wiring {
            app::CardBudget cards;
            conv::Store* store = nullptr;
        };
        auto w = std::make_shared<Wiring>();
        GwFamily fam;   // (nothing gives)
        auto set = [&](conv::StoreConfig& sc, sched::HostConfig&) {
            w->cards.init({0}, {0}, f);   // (state 0: every allocation is short, the walk runs)
            wire_giveway(w->cards, fam);
            sc.make_room = [w](int dev, size_t bytes, bool failed, uint64_t conv) {
                if (w->store) w->cards.make_room(dev, w->store->card_bytes(dev), bytes, failed, conv);
            };
            sc.shortfall = [w](int dev, size_t bytes) -> uint64_t {
                return w->store ? w->cards.shortfall(dev, w->store->card_bytes(dev), bytes) : 0;
            };
        };
        const auto p1 = prompt_of(71, 20);
        Rig r(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        w->store = r.store.get();
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;   // (the card refuses every growth from here)
        r.run();
        CHECK(!fam.order.empty());                                   // (the walk ran through the Store)
        CHECK(r.ev.s[0].finish == "memory" && r.loop->stats().memory_ends >= 1);   // (ends as today, no new end)
        const auto ref = toy::toy_greedy(p1, 300);
        CHECK(r.ev.s[0].toks.size() >= 40 &&
              std::equal(r.ev.s[0].toks.begin(), r.ev.s[0].toks.end(), ref.begin()));
    }

    {   // a chat that is being saved: rank 1 gives the clean parked copy and never touches the one being saved
        const std::string dir = temp_dir("giveway", device);
        std::atomic<bool> stuck{false};
        std::atomic<int> waiting{0};
        auto set = [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            sc.io_tap = [&](bool) {
                ++waiting;
                while (stuck) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                --waiting;
            };
        };
        GwFamily fam;
        app::CardBudget b;
        conv::Store* st = nullptr;
        b.init({0}, {1000}, f);
        b.table = true;
        b.sources.push_back({app::give_way_rank("saved_ram_copies"), "saved copies", false,
            [&](int, uint64_t w) -> uint64_t {
                const uint64_t n = st ? st->give_saved_copies(w) : 0;
                fam.order.push_back({1, w});
                return n;
            }});
        const auto pA = prompt_of(61, 20), pB = prompt_of(62, 20);
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        st = r.store.get();
        r.submit(0, pA, 8);
        r.run();
        r.submit(1, pB, 8);
        r.run();
        auto recs = r.store->records();
        CHECK(recs.size() == 2);
        conv::Record* A = recs[0];
        conv::Record* B = recs[1];
        std::string err;
        CHECK(r.store->save(*B, err) && r.store->park(*B, err));   // B: a clean parked copy (file current, tier host)
        CHECK(B->tier == conv::Tier::host && !B->dirty && !B->file.empty());
        A->dirty = true;   // (the loop's turn save of it is done; its next turn's changes make it save again)
        stuck = true;
        CHECK(r.store->begin_save(*A, err) && A->save != nullptr);   // A: being saved, its memory lent to the writer
        const uint64_t got = b.make_room(0, 1000, 300, false, 42);
        CHECK(got > 0);
        CHECK(B->tier == conv::Tier::file);                          // (B left RAM for its file)
        CHECK(A->save != nullptr && A->tier == conv::Tier::device);  // (A being saved: never touched)
        CHECK((fam.order == GWOrder{{1, 300}}));                     // (rank 1 asked once)
        stuck = false;
        r.store->wait_io();
    }
}

// The wire's sampling table as QFN's request path reads it (engines/qfn's admission_parse.hpp adm_parse:221-287):
// an absent top_p is 1.0 - the cut off - not the Params struct's 0.95 (a request that names no top_p sampled the
// whole top_k list on saguaro-qfn and would answer differently here); min_p clamps to 0..1 (adm_parse's
// std::clamp); penalty_last_n is the engine's window, 0..4096 (adm_parse's std::max, generate.cpp's
// kPenaltyWindowCap).
void sampling_parse_case() {
    g_seat = "sampling parse";
    auto ival = [](int64_t i) { wire::Value v; v.t = wire::Value::T::Int; v.i = i; return v; };
    auto dval = [](double d) { wire::Value v; v.t = wire::Value::T::Real; v.d = d; return v; };
    auto sval = [](const std::string& s) { wire::Value v; v.t = wire::Value::T::Str; v.s = s; return v; };
    // An absent key keeps QFN's request-path default: greedy, top_p 1.0, top_k 20, no penalties, no seed.
    {
        wire::Kv kv;
        std::vector<int32_t> stop;
        auto p = serve::params_from(kv, &stop);
        CHECK(sample::greedy_request(p));
        CHECK(p.top_p == 1.0f);
        CHECK(p.top_k == 20);
        CHECK(p.min_p == 0.0f);
        CHECK(p.penalty_last_n == 0);
        CHECK(p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f);
        CHECK(p.seed == 0);
        CHECK(stop.empty());
    }
    // A positive temperature samples; 0 (or below) is greedy, as QE sends no temperature key for a greedy request.
    {
        wire::Kv kv{{"temperature", dval(0.7)}};
        auto p = serve::params_from(kv, nullptr);
        CHECK(!p.greedy);
        CHECK(p.temperature == 0.7f);
        CHECK(p.top_p == 1.0f);   // (the cut off unless the request names one: QFN's default, not the struct's 0.95)
    }
    {
        wire::Kv kv{{"temperature", dval(0.0)}};
        CHECK(sample::greedy_request(serve::params_from(kv, nullptr)));
    }
    // min_p clamps to 0..1 (admission_parse.hpp:282): above 1 keeps the head alone on saguaro-qfn (clamped to 1),
    // below 0 is off (clamped to 0) - never the raw value (a min_p above 1 there sampled on, here would keep one).
    {
        wire::Kv kv{{"min_p", dval(5.0)}};
        CHECK(serve::params_from(kv, nullptr).min_p == 1.0f);
    }
    {
        wire::Kv kv{{"min_p", dval(-1.0)}};
        CHECK(serve::params_from(kv, nullptr).min_p == 0.0f);
    }
    // penalty_last_n: the engine's window caps at 4096 (generate.cpp:1084's kPenaltyWindowCap, applied at
    // generate.cpp:17020) and a negative one is 0 (admission_parse.hpp:283) - a request's huge one must not
    // size a huge penalty history per row (host_loop.cpp's hist_), as the cap did on saguaro-qfn.
    {
        wire::Kv kv{{"penalty_last_n", ival(100000)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 4096);
    }
    {
        wire::Kv kv{{"penalty_last_n", ival(2147483647)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 4096);
    }
    {
        wire::Kv kv{{"penalty_last_n", ival(-5)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 0);
    }
    // The stop ids: comma-joined, as serve/model_host.py's _sampling_kv writes them.
    {
        wire::Kv kv{{"stop", sval("12,34,0")}};
        std::vector<int32_t> stop;
        serve::params_from(kv, &stop);
        CHECK((stop == std::vector<int32_t>{12, 34, 0}));
    }
    // A request's own seed rides as it is; 0 (absent) the loop replaces with a time seed (host_loop.cpp:764).
    {
        wire::Kv kv{{"seed", ival(42)}};
        CHECK(serve::params_from(kv, nullptr).seed == 42);
    }
}

int main() {
#ifndef _WIN32
    reader_ends_with_the_loop();
#endif
    quit_cases(false);
    quit_cases(true);
    quit_between_pieces_case(false);
    quit_between_pieces_case(true);
    cancel_between_pieces_case(false);
    cancel_between_pieces_case(true);
    quit_beside_read_case(false);
    quit_beside_read_case(true);
    watchdog_rule_case();
    lone_read_case(false);
    shared_text_case(false);
    lone_call_case(false);
    lone_points_case();
    lone_read_case(true);
    shared_text_case(true);
    lone_call_case(true);
    quiet_memory_case(false);
    quiet_memory_case(true);
    watchdog_case(false);
    watchdog_case(true);
    gather_case(false);
    gather_case(true);
    for (const bool d : {false, true}) window_where_case(d, false), window_where_case(d, true);
    cases(false);
    cases(true);
    beside_cases(false);
    beside_cases(true);
    for (const bool d : {false, true}) beside_read_cases(d), memory_cases(d), wait_shortfall_cases(d), refused_cases(d), rest_cases(d), disk_cases(d), move_cases(d), lp_cases(d), root_doc_cases(d), giveway_table_cases(d);
    sampling_parse_case();
    if (g_fail) {
        std::fprintf(stderr, "host_loop_test: %d failures\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "host_loop_test: OK\n");
    return 0;
}
