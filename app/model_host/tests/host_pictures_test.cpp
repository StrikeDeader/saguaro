// app/model_host/tests/host_pictures_test.cpp - the model host's picture step on the toy family's synthetic
// tower, on CPU (host-pictures-141 step 1): the request's IMG1 blob encoded by the family's tower, the
// rows at the image tokens' places in every read path - the first read, a read beside other chats, a
// resumed or saved chat, two chats at once - a text answer running beside an encode, and the refusals.
//
// The tower is the synthetic one (toy_family.hpp): deterministic rows, no mmproj, no card.  Every case
// runs on the host seat and again on the device seat over gpu::fake, as host_loop_test's do.
//
//     ctest -R host_pictures_test   (or the binary direct)
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "gpu_fake.hpp"
#include "toy_family.hpp"
#include "glimmer/vision/glm_tower.hpp"   // (gl-pictures-141 review F1) the real seat adapter under the loop

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define TEST_GETPID() _getpid()
#else
#include <csignal>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#define TEST_GETPID() ::getpid()
#endif

namespace sm = saguaro::model;
using namespace saguaro;

#ifndef FAKE_VISION_READER
#error "FAKE_VISION_READER must name the fake program's path (the CMake target's file)"
#endif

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
double g_pic_idle_s = 10;
uint64_t g_pic_cache_bytes = sched::kPicCacheBytes;

struct Rec : sched::Events {
    struct S {
        std::vector<int32_t> toks;
        std::string finish, mode, error;
        int64_t reused = -1;
    };
    std::map<int, S> s;
    void placed(int slot, const char* mode, const char*, int64_t) override { s[slot].mode = mode; }
    void queued(int slot, bool) override {}
    void read_progress(int, int64_t, int64_t, double, int64_t) override {}
    void read_done(int slot, int64_t, int64_t reused, double, double) override { s[slot].reused = reused; }
    void token(int slot, int32_t tok) override { s[slot].toks.push_back(tok); }
    void done(int slot, int64_t, const char* finish, double, int64_t, int64_t) override { s[slot].finish = finish; }
    void failed(int slot, const std::string& m) override { s[slot].error = m; }
    std::string lost_msg;
    void lost(const std::string& m) override { lost_msg = m; }
};

// The seat's memory with a shortage switch: short_ refuses every allocation (host_loop_test's Gate).
struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    void* alloc(int dev, size_t bytes) override { return short_ ? nullptr : m->alloc(dev, bytes); }
    void release(void* p, int dev) override { m->release(p, dev); }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override { return m->copy(d, dd, s, sd, n); }
    bool device_backed() const override { return m->device_backed(); }
    std::map<int, size_t> free_on;   // a card's free bytes as the test sets them
    void mem_info(int dev, size_t* f, size_t* t) override {
        m->mem_info(dev, f, t);
        if (const auto i = free_on.find(dev); i != free_on.end()) *f = i->second;
    }
    const char* name() const override { return m->name(); }
};

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sm::Model> model;
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    // (gl-pictures-141 review F1) `custom`: the tower the model hands out in place of the family's
    // synthetic one (the caller owns it; the loop holds it at construction - the swap happens here)
    Rig(bool device, const std::string& pack, int rows = 2, int draft = 0, int resident = 4, int keep = 64,
        std::string dir = "", int chunk = 7, int pic_cache_cap = 64, std::string vision_file = "",
        int64_t retry_ms = sched::grow_wait::kRetryMs, int64_t stuck_ms = sched::grow_wait::kStuckMs,
        sm::vision::Tower* custom = nullptr, std::vector<int> part_dev = {}, int vision_dev = 0,
        std::function<void(sched::HostConfig&)> set = {}) {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        cfg.pack = pack;
        spec = toy::describe(cfg);
        model = toy::make(cfg);
        model->bind({});
        if (custom) toy::set_tower(*model, custom);
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = resident;
        sc.keep = keep;
        sc.dir = dir;
        sc.identity = conv::spec_identity(spec, "toy");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        for (size_t i = 0; i < part_dev.size(); ++i) sc.part_dev[i] = part_dev[i];
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
        sched::HostConfig hc;
        hc.rows = rows;
        hc.max_draft = draft;
        hc.chunk = chunk;
        hc.retry_ms = retry_ms;
        hc.stuck_ms = stuck_ms;
        hc.head_dev = mem->device_backed() ? 0 : -1;
        hc.vision_dev = vision_dev;
        hc.pic_idle_s = g_pic_idle_s;
        hc.pic_cache_bytes = g_pic_cache_bytes;
        hc.pic_cache_cap = pic_cache_cap;
        hc.vision_file = vision_file;
        if (set) set(hc);
        loop = std::make_unique<sched::HostLoop>(*model, spec, *store, *mem, hc, ev);
    }
    void submit(int slot, std::vector<int32_t> prompt, int max_new, const std::string& pictures = "",
                std::vector<uint64_t> img_keys = {}) {
        sched::Submit s;
        s.slot = slot;
        s.prompt = std::move(prompt);
        s.max_new = max_new;
        s.params.greedy = true;
        s.params.temperature = 0.0f;
        s.pictures = pictures;
        s.img_keys = std::move(img_keys);
        loop->submit(std::move(s));
    }
    void run(int max_steps = 100000) {
        for (int i = 0; i < max_steps && !loop->idle(); i += !store->io_pending()) loop->step();   // (a busy disk takes no turns)
    }
    toy::SyntheticTower* tower() { return toy::synth_tower(*model); }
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

// ---- the IMG1 blob's writer (serve/img1.py's layout, little-endian) ---------------------------------------------

struct Pic {
    int64_t start = -1;
    int width = 2, height = 2;
    std::vector<uint8_t> rgb;   // width x height x 3
};

void put32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(v & 0xFF);
    b.push_back((v >> 8) & 0xFF);
    b.push_back((v >> 16) & 0xFF);
    b.push_back((v >> 24) & 0xFF);
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((v >> (8 * i)) & 0xFF);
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

// (gl-pictures-141 review F1) the tower-under-the-loop case's own small files (the fake mmproj, the
// encode's hold gate)
void write_file(const std::string& path, const char* what) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f) {
        std::fwrite(what, 1, std::strlen(what), f);
        std::fclose(f);
    }
}

bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

std::string tmp_name(const char* tag) {
    return (std::filesystem::temp_directory_path() /
            (std::string("host_pictures_test-") + tag + "-" + std::to_string(TEST_GETPID()) +
             (std::string(g_seat).find("device") == 0 ? "-d" : "-h") + ".img1"))
        .string();
}

// A picture's prompt: `head` text tokens, the picture's `span` image tokens at `at`, `tail` text tokens.
std::vector<int32_t> pic_prompt(const std::vector<int32_t>& head, int span, const std::vector<int32_t>& tail,
                                int seed = 40) {
    auto p = cat(head, std::vector<int32_t>(span, 200 + seed % 50));
    return cat(p, tail);
}

// (gl-pictures-141 step 5) step and yield until the encode thread holds the encode (the cancel case's
// pattern below: a fixed step count races the thread's start), on a wall-clock budget
bool wait_encode(sched::HostLoop& loop, toy::SyntheticTower* t, int seconds = 10) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (t->encodes() == 0 && std::chrono::steady_clock::now() < deadline) {
        loop.step();
        std::this_thread::yield();
    }
    return t->encodes() > 0;
}

void cases(bool device) {
    g_seat = device ? "device seat (gpu::fake)" : "host seat";
    const std::string dir0 = (std::filesystem::temp_directory_path() /
                              ("host_pictures_test-dir-" + std::to_string(TEST_GETPID()) +
                               (device ? "-d" : "-h"))).string();

    {   // the first read: the rows go in at the image tokens' places, with the right positions
        Rig r(device, "toy-pic", 2, 0);
        const std::string blob = tmp_name("first");
        write_img1(blob, {solid(10, 77)});
        const auto head = prompt_of(1, 10), tail = prompt_of(2, 5);
        const auto prompt = pic_prompt(head, 4, tail);   // the picture's span at positions 10..13
        r.submit(0, prompt, 6, blob);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].finish == "length");
        CHECK(r.ev.s[0].toks == toy::toy_greedy(prompt, 6));   // the rows change no token the toy mixes
        CHECK(r.tower() && r.tower()->encodes() == 1);
        CHECK(!toy::pic_log_of(*r.model).empty());
        for (const auto& seen : toy::pic_log_of(*r.model)) {
            CHECK(seen.count == 1);
            CHECK(seen.spans.size() == 1 && seen.spans[0].first == 10 && seen.spans[0].second == 4);
            CHECK(seen.n_embd == 8);
            CHECK(seen.row_sum > 0);
        }
        const double sum = toy::pic_log_of(*r.model).front().row_sum;
        std::filesystem::remove(blob);
        {   // the same picture again: the same rows (the tower is deterministic)
            Rig q(device, "toy-pic", 1, 0);
            write_img1(blob, {solid(10, 77)});
            q.submit(0, prompt, 6, blob);
            q.run();
            CHECK(!toy::pic_log_of(*q.model).empty() && toy::pic_log_of(*q.model).front().row_sum == sum);
        }
        {   // another picture: another answer's rows
            Rig q(device, "toy-pic", 1, 0);
            write_img1(blob, {solid(10, 99)});
            q.submit(0, prompt, 6, blob);
            q.run();
            CHECK(!toy::pic_log_of(*q.model).empty() && toy::pic_log_of(*q.model).front().row_sum != sum);
        }
        std::filesystem::remove(blob);
    }

    {   // two pictures in one request: both at their places, in order
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("two");
        write_img1(blob, {solid(6, 11), solid(14, 22)});
        const auto prompt = cat(cat(prompt_of(3, 6), std::vector<int32_t>(4, 201)),
                                cat(prompt_of(4, 4), std::vector<int32_t>(4, 202)));
        r.submit(0, prompt, 5, blob);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.tower()->encodes() == 1);
        CHECK(!toy::pic_log_of(*r.model).empty());
        const auto& seen = toy::pic_log_of(*r.model).front();
        CHECK(seen.count == 2);
        CHECK(seen.spans.size() == 2);
        CHECK(seen.spans[0] == std::make_pair((int64_t) 6, (int64_t) 4));
        CHECK(seen.spans[1] == std::make_pair((int64_t) 14, (int64_t) 4));
        std::filesystem::remove(blob);
    }

    {   // a read beside other chats: the text answer runs beside the encode, the picture's read waits for
        // its rows and then runs (the encode is held on the test's gate: deterministic)
        Rig r(device, "toy-slow-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        CHECK(t != nullptr);
        t->gate = true;
        const std::string blob = tmp_name("beside");
        write_img1(blob, {solid(8, 33)});
        const auto text = prompt_of(5, 20);
        const auto prompt = pic_prompt(prompt_of(6, 8), 4, prompt_of(7, 4));
        r.submit(0, text, 30);
        r.submit(1, prompt, 5, blob);
        int steps = 0;
        bool text_ran = false;
        for (; steps < 2000; ++steps) {   // the text row decodes (3 ms a step) while the encode is held
            r.loop->step();
            if (r.ev.s[0].toks.size() >= 3) {
                text_ran = true;
                break;
            }
        }
        CHECK(text_ran);
        CHECK(toy::pic_log_of(*r.model).empty());        // the picture's read has not run: its rows are not there
        CHECK(r.ev.s[1].finish.empty());
        t->gate_open = true;
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(text, 30));
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        CHECK(t->encodes() == 1);
        CHECK(!toy::pic_log_of(*r.model).empty() && toy::pic_log_of(*r.model).front().spans[0].first == 8);
        std::filesystem::remove(blob);
    }

    {   // a text request right behind a picture request: both answer, the text's never waits on a picture
        Rig r(device, "toy-pic", 2, 0);
        const std::string blob = tmp_name("behind");
        write_img1(blob, {solid(10, 44)});
        const auto prompt = pic_prompt(prompt_of(8, 10), 4, prompt_of(9, 3));
        r.submit(0, prompt, 6, blob);
        const auto text = prompt_of(10, 12);
        r.submit(1, text, 8);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt, 6));
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(text, 8));
        CHECK(r.tower()->encodes() == 1);
        std::filesystem::remove(blob);
    }

    {   // two chats at once, both pictures: one encode at a time, each answer its own picture's rows
        Rig r(device, "toy-pic", 2, 0);
        const std::string b1 = tmp_name("pair1"), b2 = tmp_name("pair2");
        write_img1(b1, {solid(10, 55)});
        write_img1(b2, {solid(10, 66)});
        const auto p1 = pic_prompt(prompt_of(11, 10), 4, prompt_of(12, 3), 1);
        const auto p2 = pic_prompt(prompt_of(11, 10), 4, prompt_of(12, 3), 2);
        r.submit(0, p1, 5, b1);
        r.submit(1, p2, 5, b2);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p1, 5));
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(p2, 5));
        CHECK(r.tower()->encodes() == 2);
        std::filesystem::remove(b1);
        std::filesystem::remove(b2);
    }

    {   // a resumed chat: the next turn reuses past its picture (QFN #36's property) and answers
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("resume");
        write_img1(blob, {solid(10, 88)});
        const auto prompt = pic_prompt(prompt_of(13, 10), 4, prompt_of(14, 3));
        r.submit(0, prompt, 6, blob);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        const auto reply = r.ev.s[0].toks;
        const auto t2 = cat(cat(prompt, reply), prompt_of(15, 3));
        r.submit(1, t2, 6, blob);
        r.run();
        CHECK(r.ev.s[1].mode == "continue");
        CHECK(r.ev.s[1].reused == (int64_t) (prompt.size() + reply.size() - 1));   // the last reply token was not fed
        CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 6));
        std::filesystem::remove(blob);
    }

    {   // a saved picture chat: a restart reads the dir, the continuation comes from the file with its picture
        std::filesystem::remove_all(dir0);
        std::vector<int32_t> next;
        {
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            const std::string blob = tmp_name("saved");
            write_img1(blob, {solid(10, 123)});
            const auto prompt = pic_prompt(prompt_of(16, 10), 4, prompt_of(17, 3));
            r.submit(0, prompt, 6, blob);
            r.run();
            CHECK(r.ev.s[0].error.empty());
            next = cat(cat(prompt, r.ev.s[0].toks), prompt_of(18, 3));
            r.store->save_all();
            std::filesystem::remove(blob);
        }
        {
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            CHECK(r.store->records().size() == 1);
            const std::string blob = tmp_name("saved2");
            write_img1(blob, {solid(10, 123)});   // the same picture: the chat continues
            r.submit(0, next, 6, blob);
            r.run();
            CHECK(r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].mode == "continue");
            CHECK(r.ev.s[0].reused > 0);
            CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 6));
            std::filesystem::remove(blob);
        }
        std::filesystem::remove_all(dir0);
    }

    {   // a text question after a picture turn: the state holds the picture, so nothing is encoded again and a tower
        // that would fail now ends nothing; a new picture in the chat is encoded
        std::filesystem::remove_all(dir0);
        const std::string blob = tmp_name("after");
        std::vector<int32_t> t3;
        {
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            write_img1(blob, {solid(10, 91)});
            const auto prompt = pic_prompt(prompt_of(31, 10), 4, prompt_of(32, 3));
            r.submit(0, prompt, 6, blob, {0xaa});
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.tower()->encodes() == 1);
            r.tower()->fail_msg = "not again";
            const auto t2 = cat(cat(prompt, r.ev.s[0].toks), prompt_of(33, 3));
            r.submit(1, t2, 6, blob, {0xaa});
            r.run();
            CHECK(r.ev.s[1].error.empty() && r.ev.s[1].reused > 14);
            CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 6));
            CHECK(r.tower()->encodes() == 1);
            t3 = cat(cat(t2, r.ev.s[1].toks), prompt_of(34, 3));
            r.store->save_all();
        }
        {   // the same from the saved file; then a second picture
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            r.submit(0, t3, 6, blob, {0xaa});
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.ev.s[0].reused > 14 && r.tower()->encodes() == 0);
            auto t4 = cat(t3, r.ev.s[0].toks);
            const int64_t at = (int64_t) t4.size() + 3;
            t4 = pic_prompt(cat(t4, prompt_of(35, 3)), 4, prompt_of(36, 3));
            write_img1(blob, {solid(10, 91), solid(at, 92)});
            r.submit(1, t4, 6, blob, {0xaa, 0xbb});
            r.run();
            CHECK(r.ev.s[1].error.empty() && r.ev.s[1].reused > 14 && r.tower()->encodes() == 1);
            CHECK(r.ev.s[1].toks == toy::toy_greedy(t4, 6));
            CHECK(!toy::pic_log_of(*r.model).empty() && toy::pic_log_of(*r.model).back().count == 2);
        }
        {   // the file's keys are another picture's: the match falls away, and the read gets its rows
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            write_img1(blob, {solid(10, 93)});
            r.submit(0, t3, 6, blob, {0xcc});
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.ev.s[0].reused == 0 && r.tower()->encodes() == 1);
            CHECK(!toy::pic_log_of(*r.model).empty());
        }
        std::filesystem::remove(blob);
        std::filesystem::remove_all(dir0);
    }

    {   // (host-pictures-141 step 4) a changed picture is another chat: the same history with different
        // picture keys does not reuse (its state was read from the old picture's rows), and the first
        // chat stays for its own pictures
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("keys1"), blob2 = tmp_name("keys2");
        write_img1(blob, {solid(10, 201)});
        write_img1(blob2, {solid(10, 202)});   // another picture, the same size: the same tokens
        const auto prompt = pic_prompt(prompt_of(21, 10), 4, prompt_of(22, 3));
        r.submit(0, prompt, 6, blob, {0xaa});
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].mode == "new");
        const auto t2 = cat(cat(prompt, r.ev.s[0].toks), prompt_of(23, 3));
        // the same history, the same picture: the chat continues past its picture (QFN #36's property)
        r.submit(1, t2, 6, blob, {0xaa});
        r.run();
        CHECK(r.ev.s[1].mode == "continue");
        CHECK(r.ev.s[1].reused > 0);
        CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 6));
        std::filesystem::remove(blob);
        std::filesystem::remove(blob2);
    }

    {   // (host-pictures-141 step 4) the keys decide, not the tokens: the same history re-sent with
        // another picture (same size, so the same tokens) and different keys is another chat - the record
        // would have matched on its tokens alone
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("keys3"), blob2 = tmp_name("keys4");
        write_img1(blob, {solid(10, 211)});
        write_img1(blob2, {solid(10, 212)});
        const auto prompt = pic_prompt(prompt_of(24, 10), 4, prompt_of(25, 3));
        r.submit(0, prompt, 6, blob, {0xaa});
        r.run();
        CHECK(r.ev.s[0].error.empty());
        const auto t2 = cat(cat(prompt, r.ev.s[0].toks), prompt_of(26, 3));
        r.submit(1, t2, 6, blob2, {0xbb});   // the history's picture is now the other one
        r.run();
        CHECK(r.ev.s[1].mode == "new");
        CHECK(r.ev.s[1].reused == 0);
        CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 6));
        // and the first chat is still there for its own pictures: its continuation continues it
        const auto t3 = cat(t2, prompt_of(27, 3));
        r.submit(2, t3, 6, blob, {0xaa});
        r.run();
        CHECK(r.ev.s[2].mode == "continue");
        CHECK(r.ev.s[2].reused > 0);
        std::filesystem::remove(blob);
        std::filesystem::remove(blob2);
    }

    {   // (host-pictures-141 step 4) a saved picture chat carries its keys: a restart continues it with
        // the same keys, and takes a changed-picture request as another chat (the file-tier record's keys
        // load with the file, and the admission re-checks them once it is resident)
        std::filesystem::remove_all(dir0);
        std::vector<int32_t> t2;
        {
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            const std::string blob = tmp_name("savedk");
            write_img1(blob, {solid(10, 221)});
            const auto prompt = pic_prompt(prompt_of(28, 10), 4, prompt_of(29, 3));
            r.submit(0, prompt, 6, blob, {0xcc});
            r.run();
            CHECK(r.ev.s[0].error.empty());
            t2 = cat(cat(prompt, r.ev.s[0].toks), prompt_of(30, 3));
            r.store->save_all();
            std::filesystem::remove(blob);
        }
        {   // the same keys: the saved chat continues (the keys survived the file)
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            CHECK(r.store->records().size() == 1);
            const std::string blob = tmp_name("savedk2");
            write_img1(blob, {solid(10, 221)});
            r.submit(0, t2, 6, blob, {0xcc});
            r.run();
            CHECK(r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].mode == "continue");
            CHECK(r.ev.s[0].reused > 0);
            std::filesystem::remove(blob);
        }
        {   // another picture, another keys: the saved chat is not this request's - a new chat reads anew
            // (the file above still holds the first sub-block's save: this Rig loads it, and the admission's
            // re-check takes the changed keys as another chat)
            Rig r(device, "toy-pic", 1, 0, 4, 4, dir0);
            CHECK(r.store->records().size() == 1);
            const std::string blob = tmp_name("savedk3");
            write_img1(blob, {solid(10, 222)});
            r.submit(0, t2, 6, blob, {0xdd});
            r.run();
            CHECK(r.ev.s[0].error.empty());
            // the intake's placed event reports the file-tier match as it stands - the record's keys are
            // not in memory until its file is resident - so what the test checks is the truth the done
            // event carries: no reuse, a fresh read of the whole prompt
            CHECK(r.ev.s[0].reused == 0);
            CHECK(r.ev.s[0].toks == toy::toy_greedy(t2, 6));
            std::filesystem::remove(blob);
        }
        std::filesystem::remove_all(dir0);
    }

    {   // (mmproj-reserve-142 step 2) the picture cache: a fresh read of a picture already encoded
        // needs no encode, another picture encodes, and the limit holds (oldest out) - the fresh reads
        // use a tail the saved chat does not start with, so nothing is reused and the encode is the only
        // way the rows could come
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("cache");
        const auto head = prompt_of(41, 10);
        auto fresh = [&](int slot, int pixel, int tail_seed) {
            write_img1(blob, {solid(10, pixel)});
            const auto prompt = pic_prompt(head, 4, prompt_of(tail_seed, 5));
            r.submit(slot, prompt, 6, blob);
            r.run();
            CHECK(r.ev.s[slot].error.empty() && r.ev.s[slot].toks == toy::toy_greedy(prompt, 6));
            return prompt;
        };
        fresh(0, 77, 42);
        CHECK(r.tower()->encodes() == 1);
        const double first_sum = toy::pic_log_of(*r.model).front().row_sum;
        fresh(1, 77, 43);   // the same picture, a fresh read: the cache answers, nothing encodes
        CHECK(r.tower()->encodes() == 1);
        CHECK(toy::pic_log_of(*r.model).back().row_sum == first_sum);
        fresh(2, 99, 44);   // another picture: encoded
        CHECK(r.tower()->encodes() == 2);
        fresh(3, 77, 45);   // the first picture again: still kept
        CHECK(r.tower()->encodes() == 2);
        std::filesystem::remove(blob);
    }

    {   // (mmproj-reserve-142 step 2) the limit holds: cap 2 keeps the newest two, the oldest goes
        Rig r(device, "toy-pic", 1, 0, 4, 64, "", 7, 2);
        const std::string blob = tmp_name("cachecap");
        const auto head = prompt_of(51, 10);
        auto fresh = [&](int slot, int pixel, int tail_seed) {
            write_img1(blob, {solid(10, pixel)});
            const auto prompt = pic_prompt(head, 4, prompt_of(tail_seed, 5));
            r.submit(slot, prompt, 3, blob);
            r.run();
            CHECK(r.ev.s[slot].error.empty());
        };
        fresh(0, 1, 52);
        fresh(1, 2, 53);
        fresh(2, 3, 54);   // three pictures through a cap of 2: the first is out
        CHECK(r.tower()->encodes() == 3);
        fresh(3, 1, 55);   // the evicted first picture encodes again
        CHECK(r.tower()->encodes() == 4);
        fresh(4, 3, 56);   // the newest is still kept
        CHECK(r.tower()->encodes() == 4);
        fresh(5, 2, 57);   // and the one the re-encode pushed out encodes again
        CHECK(r.tower()->encodes() == 5);
        std::filesystem::remove(blob);
    }

    for (const uint64_t bytes : {uint64_t(300), uint64_t(100)}) {   // the limit in bytes: a toy picture's rows are 4 x 8 floats,
        // 128 bytes - 300 keeps the newest two, 100 none
        g_pic_cache_bytes = bytes;
        Rig r(device, "toy-pic", 1, 0);
        g_pic_cache_bytes = sched::kPicCacheBytes;
        const std::string blob = tmp_name("cachebytes");
        int slot = 0;
        auto encodes = [&](int pixel) {   // what a fresh read of this picture costs
            const int before = r.tower()->encodes();
            write_img1(blob, {solid(10, pixel)});
            r.submit(slot, pic_prompt(prompt_of(51, 10), 4, prompt_of(60 + slot, 5)), 3, blob);
            r.run();
            CHECK(r.ev.s[slot].error.empty());
            ++slot;
            return r.tower()->encodes() - before;
        };
        const int kept = bytes == 300 ? 0 : 1;
        CHECK(encodes(1) == 1 && encodes(2) == 1 && encodes(1) == kept);
        CHECK(encodes(3) == 1);      // the third pushes 2 out, the one used longest ago
        CHECK(encodes(1) == kept && encodes(3) == kept && encodes(2) == 1);
        std::filesystem::remove(blob);
    }

    {   // (mmproj-reserve-142 step 2) the cache is freed on unload: a new loop (another encoder file
        // too) encodes the same picture again, where the old loop's second read did not
        const std::string blob = tmp_name("cacheunload");
        write_img1(blob, {solid(10, 77)});
        const auto prompt = pic_prompt(prompt_of(61, 10), 4, prompt_of(62, 5));
        {
            Rig r(device, "toy-pic", 1, 0, 4, 64, "", 7, 64, "mmproj-a.gguf");
            r.submit(0, prompt, 4, blob);
            r.run();
            CHECK(r.tower()->encodes() == 1);
            r.submit(1, pic_prompt(prompt_of(61, 10), 4, prompt_of(63, 5)), 4, blob);
            r.run();
            CHECK(r.tower()->encodes() == 1);
        }
        {
            Rig r(device, "toy-pic", 1, 0, 4, 64, "", 7, 64, "mmproj-b.gguf");
            r.submit(0, prompt, 4, blob);
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.tower()->encodes() == 1);
        }
        std::filesystem::remove(blob);
    }

    // ---- (gl-pictures-141 step 5) R1's order's place: the park's room, the CPU fallback, the restore -------

    {   // the loan does not fit beside the model and the park makes the room: the idle conversation's K/V
        // parks before the encode starts, the asking one's stays (its read waits on the rows), and the room
        // goes back when the encode lands
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(31, 12), 6);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        conv::Record* idle_rec = r.store->records().front();
        const uint64_t idle_bytes = r.store->device_bytes(*idle_rec);
        CHECK(idle_bytes > 0 && idle_rec->tier == conv::Tier::device && !idle_rec->busy);

        t->gate = true;
        t->place_mode = 1;
        t->place_gpu = true;
        t->place_park = idle_bytes;
        const std::string blob = tmp_name("place-park");
        write_img1(blob, {solid(8, 61)});
        const auto prompt = pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4));
        r.submit(1, prompt, 5, blob);
        CHECK(wait_encode(*r.loop, t));
        CHECK(idle_rec->tier == conv::Tier::host);   // the room parked before the encode started
        CHECK(r.store->records().size() == 2);
        conv::Record* own = nullptr;
        for (conv::Record* p : r.store->records())
            if (p != idle_rec) own = p;
        CHECK(own && own->tier == conv::Tier::device);   // the asking one's stays: its read waits on it
        CHECK(t->last_gpu() && t->gpu_calls() >= 1);
        t->gate_open = true;
        r.run();
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        CHECK(idle_rec->tier == conv::Tier::device);   // the room went back when the encode landed
        std::filesystem::remove(blob);
    }

    {   // the parked chat leaves the store while the encode runs (keep 2, no session dir, a third chat): it is gone,
        // and the room's way back must not touch it (address sanitizer: a use after free)
        Rig r(device, "toy-pic", 3, 0, 4, 2);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(31, 12), 6);
        r.run();
        const uint64_t idle_id = r.store->records().front()->id;
        auto kept = [&] {
            for (conv::Record* p : r.store->records())
                if (p->id == idle_id) return true;
            return false;
        };
        t->gate = true;
        t->place_mode = 1;
        t->place_gpu = true;
        t->place_park = r.store->device_bytes(*r.store->records().front());
        const std::string blob = tmp_name("place-dropped");
        write_img1(blob, {solid(8, 61)});
        const auto prompt = pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4));
        r.submit(1, prompt, 5, blob);
        CHECK(wait_encode(*r.loop, t));
        CHECK(kept());
        const auto text = prompt_of(77, 12);
        r.submit(2, text, 4);
        for (int i = 0; i < 200; ++i) r.loop->step();
        CHECK(r.ev.s[2].toks == toy::toy_greedy(text, 4));
        CHECK(!kept());
        t->gate_open = true;
        const uint64_t restores = r.store->stats().restores;
        r.run();
        CHECK(r.store->stats().restores == restores);   // nothing to bring back
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        std::filesystem::remove(blob);
    }

    {   // pictures asked for while one is encoded: each one's place is chosen when its own encode starts, and it runs there
        Rig r(device, "toy-pic", 4, 0);
        toy::SyntheticTower* t = r.tower();
        t->gate = true;
        t->plans = {{true, 0}, {false, 0}, {true, 0}};
        std::vector<std::vector<int32_t>> prompts;
        std::vector<std::string> blobs;
        for (int i = 0; i < 3; ++i) {
            blobs.push_back(tmp_name(("place-each" + std::to_string(i)).c_str()));
            write_img1(blobs.back(), {solid(8, 61 + i)});
            prompts.push_back(pic_prompt(prompt_of(32 + i, 8), 4, prompt_of(50 + i, 4)));
        }
        r.submit(0, prompts[0], 5, blobs[0]);
        CHECK(wait_encode(*r.loop, t));
        for (int i = 1; i < 3; ++i) r.submit(i, prompts[(size_t) i], 5, blobs[(size_t) i]);
        for (int i = 0; i < 200; ++i) r.loop->step();
        CHECK(t->places == 1);
        t->gate_open = true;
        r.run();
        CHECK(t->places == 3);
        CHECK(t->ran_on_gpu() == std::vector<bool>({true, false, true}));
        for (int i = 0; i < 3; ++i) {
            CHECK(r.ev.s[i].error.empty() && r.ev.s[i].toks == toy::toy_greedy(prompts[(size_t) i], 5));
            std::filesystem::remove(blobs[(size_t) i]);
        }
    }

    {   // an encode that fails on the card runs on the CPU; one that fails there too ends its request
        Rig r(device, "toy-pic", 1, 0);
        toy::SyntheticTower* t = r.tower();
        t->fail_on_gpu = true;
        t->plans = {{true, 0}, {true, 0}};
        const std::string blob = tmp_name("place-retry");
        write_img1(blob, {solid(8, 61)});
        const auto prompt = pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4));
        r.submit(0, prompt, 5, blob);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt, 5));
        CHECK(t->ran_on_gpu() == std::vector<bool>({true, false}));
        t->fail_msg = "the picture is refused";
        write_img1(blob, {solid(8, 62)});
        r.submit(1, pic_prompt(prompt_of(34, 8), 4, prompt_of(35, 4)), 5, blob);
        r.run();
        CHECK(r.ev.s[1].error.find("the picture is refused") != std::string::npos);
        std::filesystem::remove(blob);
    }

    {   // the encoder's memory goes back before the chats parked for it do
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(31, 12), 6);
        r.run();
        conv::Record* idle_rec = r.store->records().front();
        t->plans = {{true, r.store->device_bytes(*idle_rec)}};
        t->release_held = true;
        const std::string blob = tmp_name("release-parked");
        write_img1(blob, {solid(8, 61)});
        const auto prompt = pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4));
        r.submit(1, prompt, 5, blob);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (t->releases == 0 && std::chrono::steady_clock::now() < until) {
            r.loop->step();
            std::this_thread::yield();
        }
        CHECK(t->releases == 1);
        for (int i = 0; i < 100; ++i) r.loop->step();
        CHECK(idle_rec->tier == conv::Tier::host);
        t->release_held = false;
        r.run();
        CHECK(idle_rec->tier == conv::Tier::device);
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        std::filesystem::remove(blob);
    }

    {   // nothing parked: it goes back once no picture came for pic_idle_s, and once only
        g_pic_idle_s = 0.05;
        Rig r(device, "toy-pic", 2, 0);
        g_pic_idle_s = 10;
        toy::SyntheticTower* t = r.tower();
        const std::string blob = tmp_name("release-idle");
        write_img1(blob, {solid(8, 61)});
        r.submit(0, pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4)), 5, blob);
        r.run();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (t->releases == 0 && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(t->releases == 1);
        std::filesystem::remove(blob);
    }

    {   // the host stops while a picture is encoded: it does not wait for the encode
        const std::string blob = tmp_name("stop");
        write_img1(blob, {solid(8, 61)});
        auto r = std::make_unique<Rig>(device, "toy-pic", 1, 0);
        r->tower()->gate = true;   // (never opened: the toy gives up after 30 s)
        r->submit(0, pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4)), 5, blob);
        CHECK(wait_encode(*r->loop, r->tower()));
        const auto t0 = std::chrono::steady_clock::now();
        r.reset();
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        std::filesystem::remove(blob);
    }

#if !defined(_WIN32)
    {   // the disk is full (a limit on a file's size stands in for it): the request ends, no part of a file stays
        Rig r(device, "toy-pic", 1, 0);
        const std::string blob = tmp_name("diskfull");
        Pic big;
        big.start = 8;
        big.width = big.height = 64;
        big.rgb.assign(64 * 64 * 3, 7);
        write_img1(blob, {big});
        rlimit was{}, small{};
        getrlimit(RLIMIT_FSIZE, &was);
        small = was;
        small.rlim_cur = 4096;
        const auto old = std::signal(SIGXFSZ, SIG_IGN);
        setrlimit(RLIMIT_FSIZE, &small);
        r.submit(0, pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4)), 5, blob);
        r.run();
        setrlimit(RLIMIT_FSIZE, &was);
        std::signal(SIGXFSZ, old);
        CHECK(r.ev.s[0].error.find("could not be written") != std::string::npos);
        const std::string prefix = "saguaro-host-vision-pid" + std::to_string(TEST_GETPID()) + "-";
        int left = 0;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path()))
            if (e.path().filename().string().rfind(prefix, 0) == 0) ++left, std::filesystem::remove(e.path());
        CHECK(left == 0);
        std::filesystem::remove(blob);
    }

    {   // the log line names how many chats were parked
        Rig r(device, "toy-pic", 2, 0);
        r.submit(0, prompt_of(31, 12), 6);
        r.run();
        r.tower()->plans = {{true, r.store->device_bytes(*r.store->records().front())}};
        const std::string blob = tmp_name("logcount"), log = blob + ".log";
        write_img1(blob, {solid(8, 61)});
        std::fflush(stderr);
        const int err2 = ::dup(2), to = ::open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        ::dup2(to, 2);
        r.submit(1, pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4)), 5, blob);
        r.run();
        std::fflush(stderr);
        ::dup2(err2, 2);
        ::close(err2);
        ::close(to);
        std::string text(1 << 16, 0);
        if (FILE* f = std::fopen(log.c_str(), "rb")) {
            text.resize(std::fread(text.data(), 1, text.size(), f));
            std::fclose(f);
        }
        CHECK(text.find("MiB of 1 record(s)") != std::string::npos);
        std::filesystem::remove(log);
        std::filesystem::remove(blob);
    }
#endif

    if (device) {   // two cards: the room is measured on the encoder's card - its free memory and the chats' bytes there -
        // not on the head's, and the tower is told that card
        maya::gpu::fake::Config two;
        two.device_count = 2;
        maya::gpu::fake::configure(two);
        {
            Rig r(device, "toy-pic", 2, 0, 4, 64, "", 7, 64, "", sched::grow_wait::kRetryMs, sched::grow_wait::kStuckMs,
                  nullptr, {0, 1, 1, -1}, 1);   // the cells on card 0 (the head's), the fixed parts on card 1
            r.mem->free_on = {{0, 111}, {1, 222}};
            toy::SyntheticTower* t = r.tower();
            CHECK(t->told_dev == 1);
            r.submit(0, prompt_of(31, 12), 6);
            r.run();
            conv::Record* idle_rec = r.store->records().front();
            const uint64_t there = r.store->device_bytes(*idle_rec, 1);
            CHECK(there > 0 && there < r.store->device_bytes(*idle_rec));
            CHECK(there + r.store->device_bytes(*idle_rec, 0) == r.store->device_bytes(*idle_rec));
            t->place_mode = 2;   // the card, with everything parkable parked
            t->place_gpu = true;
            const std::string blob = tmp_name("place-card");
            write_img1(blob, {solid(8, 61)});
            const auto prompt = pic_prompt(prompt_of(32, 8), 4, prompt_of(33, 4));
            r.submit(1, prompt, 5, blob);
            r.run();
            CHECK(t->facts.free_vram == 222);
            CHECK(t->facts.parkable == 2 * there);   // the idle chat's and the asking one's, on card 1 alone
            CHECK(t->last_gpu());                    // and the park made that much
            CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
            std::filesystem::remove(blob);
        }
        maya::gpu::fake::configure({});
    }

    if (device) {   // an encoder with a program of its own: its room is topped up while it is on the card, and goes back once
        uint64_t lent = 0;
        int lends = 0, back = 0;
        Rig r(device, "toy-pic", 2, 0, 4, 64, "", 7, 64, "", sched::grow_wait::kRetryMs, sched::grow_wait::kStuckMs, nullptr, {}, 0,
              [&](sched::HostConfig& hc) {
                  hc.card_lend = [&](int, uint64_t bytes) { return ++lends, lent += bytes, bytes; };
                  hc.card_back = [&](int dev) { back += dev == 0; };
              });
        toy::SyntheticTower* t = r.tower();
        t->own_card = t->gate = t->place_gpu = true;
        t->place_mode = 1;
        t->loan(UINT64_MAX / 4);   // (never free on any card)
        const std::string blob = tmp_name("room");
        write_img1(blob, {solid(8, 62)});
        const auto prompt = pic_prompt(prompt_of(34, 8), 4, prompt_of(35, 4));
        r.submit(0, prompt, 5, blob);
        CHECK(wait_encode(*r.loop, t));
        const int first = lends;
        CHECK(first >= 1 && back == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1050));
        r.loop->step();
        CHECK(lends == first + 1);   // the encode runs: again after a second, not on every step
        r.loop->step();
        CHECK(lends == first + 1 && back == 0);
        t->on_card = t->gate_open = true;
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt, 5));
        std::this_thread::sleep_for(std::chrono::milliseconds(1050));
        r.loop->step();
        CHECK(lends == first + 2 && back == 0);   // it stays for the next picture
        t->idle_up = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1050));
        CHECK(r.loop->step() && back == 1 && !t->resident());
        std::this_thread::sleep_for(std::chrono::milliseconds(1050));
        CHECK(!r.loop->step() && back == 1 && lends == first + 2);
        std::filesystem::remove(blob);
    }

    {   // the park's order: the idle conversations' K/V park oldest first - here the plan's room sits
        // strictly between the newer and the older one's bytes (the store grows by powers of two: the
        // older one's 30 cells grow to 32, the newer one's 14 stay at 16), so only the oldest-first order
        // leaves the newer one's alone (the older one's alone fills the room)
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(41, 24), 6);   // the older one's: 30 cells, grown to 32
        r.run();
        r.submit(1, prompt_of(42, 8), 6);    // the newer one's: 14 cells, at the initial 16
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[1].error.empty());
        auto recs = r.store->records();
        CHECK(recs.size() == 2);
        conv::Record* older = recs[0]->stamp <= recs[1]->stamp ? recs[0] : recs[1];
        conv::Record* newer = older == recs[0] ? recs[1] : recs[0];
        const uint64_t older_bytes = r.store->device_bytes(*older);
        const uint64_t newer_bytes = r.store->device_bytes(*newer);
        CHECK(older_bytes > newer_bytes);   // the longer conversation's K/V is the larger one's
        CHECK(older->tier == conv::Tier::device && newer->tier == conv::Tier::device);

        t->gate = true;
        t->place_mode = 1;
        t->place_gpu = true;
        t->place_park = newer_bytes + 1;   // past the newer one's, short of the older one's
        const std::string blob = tmp_name("place-order");
        write_img1(blob, {solid(8, 62)});
        const auto prompt = pic_prompt(prompt_of(43, 8), 4, prompt_of(44, 4));
        r.submit(2, prompt, 5, blob);
        CHECK(wait_encode(*r.loop, t));
        CHECK(older->tier == conv::Tier::host);    // oldest first: the older one's alone filled the room
        CHECK(newer->tier == conv::Tier::device);  // and the newer one's stayed (the order parks oldest first)
        t->gate_open = true;
        r.run();
        CHECK(r.ev.s[2].error.empty());
        CHECK(r.ev.s[2].toks == toy::toy_greedy(prompt, 5));
        CHECK(older->tier == conv::Tier::device && newer->tier == conv::Tier::device);
        std::filesystem::remove(blob);
    }

    {   // the CPU: the tower answers the CPU (the park cannot make the room), nothing parks, the encode
        // runs and the answer is the same
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(51, 12), 6);
        r.run();
        conv::Record* idle_rec = r.store->records().front();
        t->place_mode = 1;
        t->place_gpu = false;
        const std::string blob = tmp_name("place-cpu");
        write_img1(blob, {solid(8, 63)});
        const auto prompt = pic_prompt(prompt_of(52, 8), 4, prompt_of(53, 4));
        r.submit(1, prompt, 5, blob);
        r.run();
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        CHECK(!t->last_gpu() && t->gpu_calls() >= 1);   // the loop told the CPU
        CHECK(idle_rec->tier == conv::Tier::device);
        conv::Record* own = nullptr;
        for (conv::Record* p : r.store->records())
            if (p != idle_rec) own = p;
        CHECK(own && own->tier == conv::Tier::device);   // nothing parked
        std::filesystem::remove(blob);
    }

    {   // the park falls short of the plan's room: the CPU, and the partial park goes back best-effort
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        r.submit(0, prompt_of(61, 12), 6);
        r.run();
        conv::Record* idle_rec = r.store->records().front();
        t->place_mode = 1;
        t->place_gpu = true;
        t->place_park = uint64_t(1) << 30;   // past everything parkable
        const std::string blob = tmp_name("place-short");
        write_img1(blob, {solid(8, 64)});
        const auto prompt = pic_prompt(prompt_of(62, 8), 4, prompt_of(63, 4));
        r.submit(1, prompt, 5, blob);
        r.run();
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        CHECK(!t->last_gpu());   // the shortfall fell back to the CPU
        CHECK(idle_rec->tier == conv::Tier::device);   // the partial park went back
        conv::Record* own = nullptr;
        for (conv::Record* p : r.store->records())
            if (p != idle_rec) own = p;
        CHECK(own && own->tier == conv::Tier::device);   // and the asking one's too
        std::filesystem::remove(blob);
    }

    {   // the asking conversation's own K/V parks when no idle one's can make the room (the single
        // conversation's case): its read waits for the rows, the room goes back when the encode lands
        Rig r(device, "toy-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        t->gate = true;
        t->place_mode = 2;   // the GPU with everything parkable parked
        t->place_gpu = true;
        const std::string blob = tmp_name("place-own");
        write_img1(blob, {solid(8, 65)});
        const auto prompt = pic_prompt(prompt_of(71, 8), 4, prompt_of(72, 4));
        r.submit(0, prompt, 5, blob);
        CHECK(wait_encode(*r.loop, t));
        CHECK(r.store->records().size() == 1);
        conv::Record* own = r.store->records().front();
        CHECK(own->tier == conv::Tier::host);   // its own K/V parked: the encode's room
        CHECK(t->last_gpu());
        t->gate_open = true;
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(prompt, 5));
        CHECK(own->tier == conv::Tier::device);   // the room went back when the encode landed
        std::filesystem::remove(blob);
    }

    {   // (gl-pictures-141 review F1) two picture requests with the first's encode gate-held: the second's
        // admission must not delay the loop - a text row keeps decoding while the encode is held.  The tower
        // here is the family's seat adapter (GlimmerTower) over the fake program, not the toy's synthetic
        // one: the toy's set_gpu is a lock-free store (toy_family.hpp), so only the real tower holds the
        // shape F1 froze the loop thread in - the loop's set_gpu waiting on the encoder's lock for the rest
        // of an in-flight encode.  The fix: want_gpu_ is atomic and the store lock-free, so the admission
        // runs through and the loop keeps stepping (the review's scenario, both seats).
        const std::string mmproj = tmp_name("f1-mm");
        write_file(mmproj, "not a real mmproj - the fake never reads it");
        glimmer::vision::GlimmerTower::Config tc;
        tc.exe = FAKE_VISION_READER;
        tc.mmproj = mmproj;
        tc.n_embd = 8;   // the fake's READY width is the toy's embedding width
        glimmer::vision::GlimmerTower tower(tc);
        // pic_cache_cap 0: the direct encode path - encode_cached rewrites the blob to a miss file, so
        // the fake's "<blob>.hold" would never hold; this case needs the tower's encode held itself
        Rig r(device, "toy-pic", 3, 0, 4, 64, "", 7, 0, "", sched::grow_wait::kRetryMs, sched::grow_wait::kStuckMs, &tower);   // slot 0 the held picture, 1 the text, 2 the second
        const std::string blobA = tmp_name("f1-a");
        write_img1(blobA, {solid(8, 71)});
        const std::string holdA = blobA + ".hold";
        write_file(holdA, "1");
        const auto promptA = pic_prompt(prompt_of(81, 8), 4, prompt_of(82, 4));
        r.submit(0, promptA, 5, blobA);
        const auto text = prompt_of(83, 20);
        r.submit(1, text, 3);
        // step until the fake holds A's encode (its marker): the tower's lock is across the encode now
        bool held = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!file_exists(blobA + ".held") && std::chrono::steady_clock::now() < deadline) {
            r.loop->step();
            std::this_thread::yield();
        }
        held = file_exists(blobA + ".held");
        CHECK(held);
        // the second picture request: admitted while A's encode runs - its pic_place's set_gpu must return
        // without waiting (F1: with the lock the loop froze here for the rest of A's encode)
        const std::string blobB = tmp_name("f1-b");
        write_img1(blobB, {solid(8, 72)});
        const auto promptB = pic_prompt(prompt_of(84, 8), 4, prompt_of(85, 4));
        r.submit(2, promptB, 5, blobB);
        const auto t0 = std::chrono::steady_clock::now();
        bool text_ran = false;
        for (int i = 0; i < 20000; ++i) {
            r.loop->step();
            if (r.ev.s[1].toks.size() >= 3) {
                text_ran = true;
                break;
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(text_ran);
        CHECK(secs < 3.0);   // the loop kept stepping while the encode was held (F1)
        CHECK(file_exists(holdA));   // and the encode was still held at that moment
        // release and finish: both pictures answer, the text answered above
        std::remove(holdA.c_str());
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(promptA, 5));
        CHECK(r.ev.s[1].toks == toy::toy_greedy(text, 3));
        CHECK(r.ev.s[2].error.empty());
        CHECK(r.ev.s[2].toks == toy::toy_greedy(promptB, 5));
        std::remove(blobA.c_str());
        std::remove(blobB.c_str());
        std::remove(holdA.c_str());
        std::remove((blobA + ".held").c_str());
        std::remove(mmproj.c_str());
    }

    {   // a cancel while its encode is held: the request ends, the host goes on
        Rig r(device, "toy-slow-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        t->gate = true;
        const std::string blob = tmp_name("cancel");
        write_img1(blob, {solid(10, 200)});
        const auto prompt = pic_prompt(prompt_of(19, 10), 4, prompt_of(20, 3));
        r.submit(0, prompt, 6, blob);
        // (host-pictures-141 step 4) the encode's thread takes a moment to start - its creation and
        // scheduling run to a millisecond or more, and these steps run in microseconds (2000 of them
        // under a millisecond): step and yield until it holds the encode, on a wall-clock budget.  A
        // fixed step count raced the thread's start and lost most of the time (the check below failed
        // on one seat or the other on most runs before this)
        const auto hold_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (t->encodes() == 0 && std::chrono::steady_clock::now() < hold_deadline) {
            r.loop->step();
            std::this_thread::yield();
        }
        CHECK(t->encodes() == 1);
        r.loop->cancel(0);
        t->gate_open = true;
        r.run();
        CHECK(r.ev.s[0].finish == "cancel");
        const auto text = prompt_of(21, 9);
        r.submit(1, text, 5);
        r.run();
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(text, 5));
        std::filesystem::remove(blob);
    }

    {   // a cancel abandons the encode itself: the gate is never opened, yet the next picture encodes
        // and no .sve answer file is left behind (host-encode-stop-142 step 1)
        Rig r(device, "toy-slow-pic", 2, 0);
        toy::SyntheticTower* t = r.tower();
        t->gate = true;
        const std::string blob = tmp_name("abandon");
        write_img1(blob, {solid(10, 200)});
        const auto prompt = pic_prompt(prompt_of(19, 10), 4, prompt_of(20, 3));
        r.submit(0, prompt, 6, blob);
        const auto hold_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (t->encodes() == 0 && std::chrono::steady_clock::now() < hold_deadline) {
            r.loop->step();
            std::this_thread::yield();
        }
        CHECK(t->encodes() == 1);
        r.loop->cancel(0);
        // the encode abandons on its own: run the loop (no gate release) until the request ends
        const auto end_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (r.ev.s[0].finish.empty() && std::chrono::steady_clock::now() < end_deadline) {
            r.loop->step();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(r.ev.s[0].finish == "cancel");
        CHECK(r.loop->idle());
        // the abandoned job must not hold the encoder thread: a second picture answers promptly
        t->gate = false;
        const std::string blob2 = tmp_name("abandon2");
        write_img1(blob2, {solid(10, 201)});
        r.submit(1, prompt, 5, blob2);
        const auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (r.ev.s[1].finish.empty() && std::chrono::steady_clock::now() < done_deadline) {
            r.loop->step();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(prompt, 5));
        CHECK(t->encodes() == 2);
        // no answer file for either job remains in the temp folder
        const std::string prefix = "saguaro-host-vision-pid" + std::to_string(TEST_GETPID()) + "-";
        int left = 0;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path()))
            if (e.path().filename().string().rfind(prefix, 0) == 0) ++left;
        CHECK(left == 0);
        std::filesystem::remove(blob);
        std::filesystem::remove(blob2);
    }

    {   // a row waiting for its encode is not running: a text row short of memory ends on the stuck clock
        // while a picture encode is gate-held (host-encode-stop-142 step 2)
        Rig r(device, "toy-slow-pic", 2, 0, 4, 64, "", 7, 64, "", 20, 100);
        toy::SyntheticTower* t = r.tower();
        t->gate = true;
        const std::string blob = tmp_name("waiting");
        write_img1(blob, {solid(10, 202)});
        r.submit(0, pic_prompt(prompt_of(19, 10), 4, prompt_of(20, 3)), 6, blob);
        while (t->encodes() == 0) {
            r.loop->step();
            std::this_thread::yield();
        }
        const auto p1 = prompt_of(31, 300);
        r.submit(1, p1, 300);
        while (r.ev.s[1].toks.size() < 40) r.loop->step();
        r.mem->short_ = true;   // nothing can grow: the text row holds, and only its own stuck clock may end it
        const auto end_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (r.loop->stats().memory_ends == 0 && std::chrono::steady_clock::now() < end_deadline) {
            r.loop->step();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(r.loop->stats().memory_ends == 1);
        CHECK(r.ev.s[1].finish == "memory");
        CHECK(r.ev.s[0].finish.empty());   // the picture row is untouched: it never ran
        t->gate = false;
        r.mem->short_ = false;
        r.loop->cancel(0);
        r.run();
        std::filesystem::remove(blob);
    }

    {   // the refusals: no tower, not IMG1, the tower's answer short, the rows past the prompt, no placement
        {   // a family without a tower refuses the picture request by name
            Rig r(device, "toy", 1, 0);
            const std::string blob = tmp_name("notower");
            write_img1(blob, {solid(2, 9)});
            r.submit(0, prompt_of(22, 8), 4, blob);
            r.run();
            CHECK(r.ev.s[0].finish == "error");
            CHECK(r.ev.s[0].error.find("serves no pictures") != std::string::npos);
            std::filesystem::remove(blob);
        }
        {   // a blob that is not IMG1
            Rig r(device, "toy-pic", 1, 0);
            const std::string blob = tmp_name("garbage");
            {
                FILE* f = std::fopen(blob.c_str(), "wb");
                std::fputs("not a picture", f);
                std::fclose(f);
            }
            r.submit(0, prompt_of(23, 8), 4, blob);
            r.run();
            CHECK(r.ev.s[0].finish == "error");
            CHECK(r.ev.s[0].error.find("IMG1") != std::string::npos);
            std::filesystem::remove(blob);
        }
        {   // the tower answers fewer records than the blob has pictures
            Rig r(device, "toy-pic", 1, 0);
            r.tower()->drop_records = 1;
            const std::string blob = tmp_name("shortrec");
            write_img1(blob, {solid(6, 5), solid(14, 6)});
            r.submit(0, cat(cat(prompt_of(3, 6), std::vector<int32_t>(4, 201)),
                             cat(prompt_of(4, 4), std::vector<int32_t>(4, 202))), 4, blob);
            r.run();
            CHECK(r.ev.s[0].finish == "error");
            CHECK(r.ev.s[0].error.find("records for") != std::string::npos);
            std::filesystem::remove(blob);
        }
        {   // the picture's rows run past the prompt
            Rig r(device, "toy-pic", 1, 0);
            const std::string blob = tmp_name("past");
            write_img1(blob, {solid(16, 7)});   // the prompt is 17 tokens: 16 + 4 rows do not fit in it
            const auto prompt = prompt_of(24, 17);
            r.submit(0, prompt, 4, blob);
            r.run();
            CHECK(r.ev.s[0].finish == "error");
            CHECK(r.ev.s[0].error.find("run past the prompt") != std::string::npos);
            std::filesystem::remove(blob);
        }
        {   // a blob that places no embeddings (start -1)
            Rig r(device, "toy-pic", 1, 0);
            const std::string blob = tmp_name("nostart");
            Pic p = solid(-1, 8);
            write_img1(blob, {p});
            r.submit(0, prompt_of(25, 10), 4, blob);
            r.run();
            CHECK(r.ev.s[0].finish == "error");
            CHECK(r.ev.s[0].error.find("places no embeddings") != std::string::npos);
            std::filesystem::remove(blob);
        }
    }

    if (g_fail == 0)
        std::fprintf(stderr, "[%s] host_pictures_test: all checks passed\n", g_seat);
}

}  // namespace

int main() {
    toy::register_toy();
    cases(false);
    cases(true);
    if (g_fail) {
        std::fprintf(stderr, "host_pictures_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("host_pictures_test: OK\n");
    return 0;
}