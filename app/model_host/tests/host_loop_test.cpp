// app/model_host/tests/host_loop_test.cpp - the model host's loop on the toy family, on CPU: every case on the host
// seat and again on the device seat over gpu::fake (runtime/mem/src/part_memory_device.cpp + backend_cuda.cpp
// against src/gpu/fake/compat).
//
// The cases: greedy equals the reference; drafting changes no token and accepts some drafts; two rows decode in
// one step; a third request waits for a row; a cancel ends one row and not the other; a continuation reuses the
// whole history; an edited reply reuses the reply-start checkpoint; park + restore over the resident limit; a
// save to the session dir, a new store (a restart) and a continuation from the file; a seeded sampled request
// repeats; stop / length; a bad prompt fails alone.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "toy_family.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <string>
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
        std::string finish, mode, error;
        int64_t reused = -1, accepted = 0, offered = 0;
        bool waited = false;
    };
    std::map<int, S> s;
    void placed(int slot, const char* mode, const char*, int64_t) override { s[slot].mode = mode; }
    void queued(int slot, bool admitted) override {
        if (!admitted) s[slot].waited = true;
    }
    void read_progress(int, int64_t, int64_t, double, int64_t) override {}
    void read_done(int slot, int64_t, int64_t reused, double, double) override { s[slot].reused = reused; }
    void token(int slot, int32_t tok) override { s[slot].toks.push_back(tok); }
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
// that many of the next copies.
struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;
    int bad_copies = 0;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    void* alloc(int dev, size_t bytes) override { return short_ ? nullptr : m->alloc(dev, bytes); }
    void release(void* p, int dev) override { m->release(p, dev); }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override {
        if (bad_copies > 0) return --bad_copies, false;
        if (toy::faults().lost) return false;   // (a sticky device error: nothing answers)
        return m->copy(d, dd, s, sd, n);
    }
    bool device_backed() const override { return m->device_backed(); }
    void mem_info(int dev, size_t* f, size_t* t) override { m->mem_info(dev, f, t); }
    const char* name() const override { return m->name(); }
};

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sm::Model> model;
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    Rig(bool device, int rows, int draft, int resident = 4, int keep = 64, std::string dir = "", int chunk = 7,
        int32_t turn = -1, int64_t max_cells = toy::kContext) {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        spec = toy::describe(cfg);
        model = toy::make(cfg);
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;   // small: the conversations grow
        sc.max_cells = max_cells;
        sc.resident = resident;
        sc.keep = keep;
        sc.dir = dir;
        sc.identity = conv::spec_identity(spec, "toy");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
        sched::HostConfig hc;
        hc.rows = rows;
        hc.max_draft = draft;
        hc.chunk = chunk;
        hc.turn_token = turn;
        hc.head_dev = mem->device_backed() ? 0 : -1;
        loop = std::make_unique<sched::HostLoop>(*model, spec, *store, *mem, hc, ev);
    }
    void submit(int slot, std::vector<int32_t> prompt, int max_new, int32_t stop = -1, double temp = 0, uint64_t seed = 0) {
        sched::Submit s;
        s.slot = slot;
        s.prompt = std::move(prompt);
        s.max_new = max_new;
        s.params.greedy = temp <= 0;
        s.params.temperature = (float) temp;
        s.params.seed = seed;
        if (stop >= 0) s.stop = {stop};
        loop->submit(std::move(s));
    }
    void run(int max_steps = 100000) {
        for (int i = 0; i < max_steps && !loop->idle(); ++i) loop->step();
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
            CHECK(r.ev.s[0].finish == "error");   // nothing allocates: the request fails, the conversation stays
            r.mem->short_ = false;
            CHECK(r.store->records().size() == 1 && r.store->records()[0]->tier == conv::Tier::file);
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
    {   // F10: a corrupt session file (a huge blob length; a blob shorter than its part) is refused, never
        // allocated or restored: the request reads anew
        for (int how = 0; how < 2; ++how) {
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-bad-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            std::vector<int32_t> next;
            {
                Rig r(device, 1, 0, 4, 4, dir);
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
            Rig r(device, 2, 0);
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

}  // namespace

int main() {
    cases(false);
    cases(true);
    if (g_fail) {
        std::fprintf(stderr, "host_loop_test: %d failures\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "host_loop_test: OK\n");
    return 0;
}
