// CPU-only tests for --session-dir (include/saguaro_qfn/core/session_dir.hpp): write-behind, supersede, claim, caps,
// fetch, preload, foreign files.  Built with -DSAGUARO_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model.
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/core/conversation_memory.hpp"
#include "saguaro_qfn/core/progress.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

ConversationCheckpoint head(const std::vector<int32_t>& ids, uint8_t seed) {
    ConversationCheckpoint c;
    c.ids = ids;
    c.gdn = bytes_of(513, seed); c.ple = bytes_of(17, seed); c.tails = bytes_of(33, seed);
    c.dead = bytes_of(8, seed); c.block_pos = bytes_of(8, seed);
    c.used = seed;
    return c;
}

std::vector<int32_t> tokens(int32_t base, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + int32_t(i);
    return v;
}

// a conversation: `ids` live, checkpoints at 1/4 and 1/2 of it, one small K/V layer; `stages` later stage images
SavedConversation conv(const std::vector<int32_t>& ids, uint8_t seed, int stages = 0) {
    auto one = [&](int64_t lo, int64_t hi, uint8_t s) {
        SavedConversation c;
        for (size_t i = 0; i < c.geometry.size(); ++i) c.geometry[i] = int64_t(7 + i);
        c.layer_lo = lo; c.layer_hi = hi;
        c.cvec = false;   // (the default is true)
        c.live = head(ids, s);
        c.checkpoints = {head({ids.begin(), ids.begin() + ids.size() / 4}, s + 1),
                         head({ids.begin(), ids.begin() + ids.size() / 2}, s + 2)};
        ConversationKv kv;
        kv.format = 2; kv.cells = 64; kv.heads = 1; kv.head_dim = 8; kv.page_size = 64; kv.idx_dim = 4;
        kv.k.resize(1000 + s); kv.v.resize(900 + s);
        c.kv.push_back(std::move(kv));
        return c;
    };
    SavedConversation c = one(0, stages ? 10 : 48, seed);
    for (int k = 0; k < stages; ++k) c.stage_images.push_back(one(10 + 12 * k, 22 + 12 * k, uint8_t(seed + 10 * (k + 1))));
    return c;
}

// an image's K/V as the streamed sources write_now takes (the engine reads them off the GPU)
std::vector<SessionKvSource> sources_of(const SavedConversation& full) {
    std::vector<SessionKvSource> src;
    for (const auto& k : full.kv) {
        SessionKvSource x;
        x.format = k.format; x.cells = k.cells; x.heads = k.heads; x.head_dim = k.head_dim;
        x.page_size = k.page_size; x.pooled_rows = k.pooled_rows; x.idx_dim = k.idx_dim;
        const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        for (size_t i = 0; i < 5; ++i) x.sizes[i] = parts[i]->size();
        x.read = [parts](size_t part, size_t at, void* dst, size_t n) { return parts[part]->read(dst, at, n); };
        src.push_back(std::move(x));
    }
    return src;
}

size_t session_files(const fs::path& d) {
    size_t n = 0;
    for (const auto& e : fs::directory_iterator(d)) n += e.path().extension() == ".session";
    return n;
}

// what the folder counts toward its cap: every file's size as the folder's stat seam measures it.  opts() sets the
// seam to the file's size as written: a file system's own block report (st_blocks) lags the write and compresses on
// some of them (ZFS), which the cap checks below must not depend on - the product still counts real disk use
uint64_t folder_bytes(const fs::path& d) {
    uint64_t n = 0;
    for (const auto& e : fs::directory_iterator(d)) {
        if (!e.is_regular_file()) continue;
        std::error_code ec;
        const uint64_t s = fs::file_size(e.path(), ec);
        n += ec ? 0 : s;
    }
    return n;
}

SessionDir::Options opts(const fs::path& d, const SessionFileIdentity& id, int stages = 0) {
    SessionDir::Options o;
    o.dir = d.string();
    o.id = id;
    o.write_delay = std::chrono::milliseconds(0);
    o.min_free_bytes = 0;
    o.keep_free_bytes = 0;   // (the scenarios hold on any test box's disk; the reserve has its own below)
    o.append = false;   // (these scenarios are about the folder, on v1/v2 files; the appending files have their own below)
    // the cap checks measure through this seam (folder_bytes() reads the same source): a file system's block report
    // can lag the write or shrink it (ZFS: st_blocks arrives seconds after the write, lz4 compresses it away)
    o.stat_bytes = [](const std::string& p) {
        std::error_code ec;
        const uint64_t n = (uint64_t) fs::file_size(p, ec);
        return ec ? 0 : n;
    };
    if (std::getenv("SESSION_DIR_TEST_LOG")) o.log = [](const std::string& m) { std::fprintf(stderr, "  [dir] %s\n", m.c_str()); };
    for (int k = 0; k < stages; ++k) o.limits.stages.emplace_back();
    return o;
}
} // namespace

int main() {
    {   // issue #4: the exit save's budget (session_dir.hpp exit_save_budget_s)
        check(exit_save_budget_s(0, 0.0) == kExitSaveMinS, "nothing to write: the floor");
        // 7.57 GB (the 548K conversation) at an NVMe's 1.5 GB/s: 7.6 s + 5 = 12.6 s
        const double nvme = exit_save_budget_s(7570000000ull, 1.5e9);
        check(nvme > 12.0 && nvme < 13.0, "7.57 GB at 1.5 GB/s: ~12.6 s");
        // nothing measured yet: the assumed 100 MB/s, 7.57 GB -> 118.6 s
        const double assumed = exit_save_budget_s(7570000000ull, 0.0);
        check(assumed > 118.0 && assumed < 119.0, "7.57 GB at the assumed rate: ~118.6 s");
        check(exit_save_budget_s(1ull << 40, 0.0) == kExitSaveMaxS, "a terabyte: the ceiling");
    }
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    // Q11: with SAGUARO_CKPT_SPREAD on (the default) a file carries the spread set; this suite pins the OFF rule
    // for its one-checkpoint expectations (the spread pick itself: conversation_file_test, conversation_cache_test)
    const fs::path dir = fs::temp_directory_path() / ("strata-sessiondir-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0xabcdef0123456789ull, 0x1122334455667788ull};

    const auto a = tokens(1000, 4000);
    auto a2v = a; for (int32_t t : tokens(9000, 500)) a2v.push_back(t);    // A, two turns later
    const auto b = tokens(50000, 3000);                                       // another conversation
    {
        SessionDir sd(opts(dir, id));
        sd.open();
        check(sd.files() == 0, "an empty folder");
        sd.write(std::make_shared<SavedConversation>(conv(a, 1)));
        sd.flush();
        check(sd.files() == 1 && session_files(dir) == 1, "a parked conversation is written");
        sd.write(std::make_shared<SavedConversation>(conv(a2v, 2)));
        sd.flush();
        check(sd.files() == 1 && session_files(dir) == 1, "the same conversation further on replaces its file");
        sd.write(std::make_shared<SavedConversation>(conv(b, 3)));
        sd.flush();
        check(sd.files() == 2, "another conversation gets its own file");
        // issue #4: the exit save's budget - the folder's rate (none measured below 64 MiB), what is left to write
        check(sd.pending_bytes() == 0, "nothing pending after a flush");
        check(sd.write_rate() == 0.0, "no rate from a few small writes");

        {   // the root: a new chat of the same agent shares A's first 300 tokens only - found as written and as read back
            const fs::path dr = dir / "root";
            fs::create_directories(dr);
            auto with_root = conv(a2v, 2);
            auto root = with_root.checkpoints.front();
            root.ids.assign(a2v.begin(), a2v.begin() + 300);
            root.imgs.clear();
            root.root = true;
            with_root.checkpoints.insert(with_root.checkpoints.begin(), root);
            for (size_t k = 0; k < with_root.stage_images.size(); ++k) {
                auto part = with_root.stage_images[k].checkpoints.front();
                part.ids = root.ids; part.imgs.clear(); part.root = true;
                with_root.stage_images[k].checkpoints.insert(with_root.stage_images[k].checkpoints.begin(), part);
            }
            auto fresh = std::vector<int32_t>(a2v.begin(), a2v.begin() + 300);
            for (int32_t t : tokens(70000, 200)) fresh.push_back(t);
            auto close = std::vector<int32_t>(a2v.begin(), a2v.begin() + 299);
            for (int32_t t : tokens(70000, 200)) close.push_back(t);
            {
                SessionDir s2(opts(dr, id));
                s2.open();
                s2.write(std::make_shared<SavedConversation>(with_root));
                s2.flush();
                check(s2.best_tokens(fresh, {}, false) == 300, "the root is found in a file as written");
            }
            SessionDir s3(opts(dr, id));
            s3.open();
            check(s3.best_tokens(fresh, {}, false) == 300, "and in one the folder opened");
            check(s3.best_tokens(close, {}, false) == 0, "a prompt that leaves before it takes nothing");
            check(s3.best_tokens(fresh, {{100, 5}}, false) == 0, "nor one with a picture there");
            int64_t rt = 0;
            const auto r = s3.fetch(fresh, {}, false, 0, rt);
            check(r && rt == 300, "fetch: the new chat reads on from the root");
        }

        auto prompt = a2v; prompt.push_back(77);
        int64_t t = 0;
        auto got = sd.fetch(prompt, {}, false, 0, t);
        check(got && got->live.ids == a2v && t == (int64_t) a2v.size(), "fetch: the conversation the prompt continues");
        check(!sd.fetch(prompt, {}, false, (int64_t) a2v.size(), t), "fetch: nothing when the cache already has as much");
        // the client rewrote the tail: the live tokens no longer match, the deepest checkpoint does
        auto rewritten = std::vector<int32_t>(a2v.begin(), a2v.begin() + 3000); rewritten.push_back(-5); rewritten.push_back(6);
        got = sd.fetch(rewritten, {}, false, 0, t);
        check(got && t == (int64_t) a2v.size() / 2, "fetch: from the deepest checkpoint after a rewritten tail");
        check(got->checkpoints.size() == 2, "files hold the deepest checkpoint and its floor");
        // PLAN-turn3-reasoning-prefix: the history re-rendered below the deepest checkpoint (an earlier turn's
        // reasoning dropped) - the floor still matches, so the file is found and the read resumes there, not at 0
        auto below = std::vector<int32_t>(a2v.begin(), a2v.begin() + 1500); below.push_back(-7); below.push_back(8);
        check(sd.best_tokens(below, {}, false) == (int64_t) a2v.size() / 4, "the folder index finds the floor");
        got = sd.fetch(below, {}, false, 0, t);
        check(got && t == (int64_t) a2v.size() / 4, "fetch: from the floor after a re-render below the deepest");
        check(!sd.fetch(tokens(70000, 100), {}, false, 0, t), "fetch: no match for an unknown conversation");
        check(!sd.fetch(prompt, {}, true, 0, t), "fetch: another steering mode does not match");

        // claim: a conversation taken back before its delayed write is never written
        SessionDir::Options slow = opts(dir, id);
        slow.write_delay = std::chrono::milliseconds(60000);
        SessionDir sd2(slow);
        sd2.open();
        auto c = std::make_shared<SavedConversation>(conv(tokens(80000, 2000), 4));
        sd2.write(c);
        sd2.claim(c.get());
        sd2.flush();
        check(session_files(dir) == 2, "claim drops a queued write");

        // claim during a running write: the write is cancelled at its next block, leaves no file (temporary or
        // published), and claim returns long before the write would have ended
        {
            std::atomic<bool> writing{false};
            std::atomic<int> blocks{0};
            SessionDir::Options moving = opts(dir, id);
            moving.write_delay = std::chrono::milliseconds(0);
            moving.write_block = [&] {
                writing = true;
                ++blocks;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            SessionDir sd3(moving);
            sd3.open();
            auto w = std::make_shared<SavedConversation>(conv(tokens(90000, 2000), 4));
            const size_t entries_before = std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
            sd3.write(w);
            while (!writing) std::this_thread::yield();
            const auto t0 = std::chrono::steady_clock::now();
            sd3.claim(w.get());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(ms < 1500.0, "claim stops a running write within about one block");
            check(blocks.load() <= 3, "the cancelled write stops at its next block");
            check(session_files(dir) == 2, "a cancelled write publishes no file");
            const size_t entries_after = std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
            check(entries_after == entries_before, "a cancelled write leaves no temporary file");
            check(std::strcmp(progress().where.load(), "request") == 0, "claim puts the stage back");
            // the same conversation written again later is not cancelled by the old claim (and leaves the folder as
            // the caps test below expects it: A, B and this one)
            auto w2 = std::make_shared<SavedConversation>(conv(tokens(90000, 2000), 4));   // (the same conversation again)
            sd3.write(w2);
            sd3.flush();
            check(session_files(dir) == 3, "a write after a cancelled one completes");
        }
    }
    // a parked conversation still inside its write delay at exit: written by flush, and by the destructor alone
    {
        SessionDir::Options slow = opts(dir, id);
        slow.write_delay = std::chrono::milliseconds(600000);
        const size_t before = session_files(dir);
        {
            SessionDir sd(slow);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(tokens(110000, 1500), 7)));
            check(session_files(dir) == before, "delay: not written yet");
            const auto t0 = std::chrono::steady_clock::now();
            sd.flush();
            check(session_files(dir) == before + 1 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30),
                  "flush writes a delayed image at once");
            sd.write(std::make_shared<SavedConversation>(conv(tokens(120000, 1500), 8)));
        }   // destructor only
        check(session_files(dir) == before + 2, "the destructor writes what is still queued");
        for (const auto& e : fs::directory_iterator(dir)) {   // leave the folder as the caps test expects it
            SessionPeek pk; std::string err;
            if (session_file_peek(e.path().string(), id, pk, err) && !pk.live.ids.empty() &&
                (pk.live.ids[0] == 110000 || pk.live.ids[0] == 120000)) fs::remove(e.path());
        }
    }
    // caps: the oldest file goes - and the line names the file-count limit, not the size cap
    {
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options o = opts(dir, id);
        o.max_files = 2;
        std::string events;
        o.event = [&](const std::string& e) { events += e + "\n"; };
        o.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        SessionDir sd(o);
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(tokens(90000, 1000), 5)));
        sd.flush();
        check(sd.files() == 2 && session_files(dir) == 2, "max_files drops the least recently used");
        check(events.find("sess_why=count") != std::string::npos && events.find("sess_why=lru") == std::string::npos,
              "and says it was the number of files, not their size");
        {
            std::lock_guard<std::mutex> g(said_mu);
            bool named = false;
            for (const std::string& m : said)
                named |= m.find("file limit (1 removed: 2 files at most, 3 found: the 1 oldest go)") != std::string::npos;
            check(named, "max_files: the drop line names the file-count limit with its value and the present count");
        }
        int64_t t = 0;
        auto pb = b; pb.push_back(1);
        check(!sd.fetch(pb, {}, false, 0, t), "the dropped one was B: written after A, but A was RESUMED since");
        auto p = a2v; p.push_back(1);
        check(sd.fetch(p, {}, false, 0, t).has_value(), "A, resumed most recently before the new one, is kept");
    }
    // a restart: the index comes back from the folder, the preload reads the newest first
    {
        SessionDir::Options o = opts(dir, id);
        o.preload_bytes = 1ull << 30;
        o.preload_files = 1;
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 2, "reopen: both files indexed");
        sd.start_preload();
        std::vector<SavedConversation> pre;
        for (int i = 0; i < 200 && pre.empty(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            pre = sd.take_preloaded();
        }
        check(pre.size() == 1 && pre[0].live.ids == a2v, "preload: the most recently used file (A, resumed last), within its budget");
    }
    // a file of another identity is deleted at open
    {
        SessionDir sd(opts(dir, {id.model ^ 1, id.config}));
        sd.open();
        check(sd.files() == 0 && session_files(dir) == 0, "foreign files are deleted");
    }
    // saves of a retired identity (Metal: before the position fix): never continued - a cache, so they are removed at
    // open, told by their header and said in one line; a direct read is refused; a new save of the same conversation
    // is the one restored, and a truly foreign file goes as before
    for (const bool append : {false, true}) {
        if (append && !session_log_supported()) continue;
        const fs::path dr = fs::temp_directory_path() / ("strata-sessiondir-retired-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dr);
        auto names = [&] {
            std::set<std::string> n;
            for (const auto& e : fs::directory_iterator(dr)) n.insert(e.path().filename().string());
            return n;
        };
        const uint64_t yarn = 0x9e3779b97f4a7c15ull;
        const auto old_ids = tokens(700000, 2000);
        auto put = [&](const SessionFileIdentity& as, int32_t base, uint8_t level) {
            SessionDir::Options o = opts(dr, as);
            o.id_yarn = {as.model, as.config ^ yarn};
            o.append = append;
            SessionDir sd(o);
            sd.open();
            SavedConversation c = conv(tokens(base, 2000), 41);
            c.live.rope_level = level;
            for (auto& k : c.checkpoints) k.rope_level = level;
            sd.write(std::make_shared<SavedConversation>(std::move(c)));
            sd.flush();
        };
        put(id, 700000, 0);
        put(id, 710000, 1);   // (the YaRN identity's retired save)
        std::set<std::string> old = names();
        check(old.size() == 2, "retired: two saves of the old identity");
        // a file of neither identity, written elsewhere (an open() of its own would delete the two)
        const std::string foreign = "00000000000000ff.session";
        size_t b = 0;
        std::string err;
        check(session_file_write((dr / foreign).string(), conv(tokens(720000, 500), 42), {id.model, 0x99}, b, err), "retired: a foreign file");

        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options o = opts(dr, {id.model, id.config ^ 0xf00d, id.config});
        o.id_yarn = {id.model, o.id.config ^ yarn, id.config ^ yarn};
        o.append = append;
        o.log = [&](const std::string& m) { std::lock_guard<std::mutex> lk(said_mu); said.push_back(m); };
        auto lines = [&] {
            std::lock_guard<std::mutex> lk(said_mu);
            size_t n = 0;
            for (const auto& m : said) n += m.find("removed 2 conversation file(s)") == 0;
            return n;
        };
        // before the open: each is told by its header under the new identity, and a direct read refuses it
        for (const auto& n : old) {
            const std::string p = (dr / n).string();
            const SessionFileIdentity& as = session_file_retired(p, o.id) ? o.id : o.id_yarn;
            check(session_file_retired(p, as), "retired: told by its header");
            SavedConversation x;
            check(!session_file_read(p, as, x, b, err), "retired: a direct read is refused");
        }
        auto same = old_ids; same.push_back(1);
        int64_t t = 0;
        {
            SessionDir sd(o);
            sd.open();
            check(sd.files() == 0 && names().empty(), "retired: removed at open, not indexed; the foreign file is deleted too");
            check(lines() == 1, "retired: one line for the lot");
            check(!sd.fetch(same, {}, false, 0, t), "retired: not offered");
            sd.write(std::make_shared<SavedConversation>(conv(old_ids, 43)));   // the same conversation, read again
            sd.flush();
            check(sd.files() == 1 && names().size() == 1, "retired: a new save of the conversation is written");
            const auto got = sd.fetch(same, {}, false, 0, t);
            check(got && got->live.ids == old_ids && t == (int64_t) old_ids.size() && got->live.gdn == bytes_of(513, 43),
                  "retired: the new save is the one restored");
        }
        {
            SessionDir sd(o);
            sd.open();
            check(sd.files() == 1 && lines() == 1, "retired: a restart finds the new save, nothing left to remove");
        }
        fs::remove_all(dr);
    }
    // a layer split: v2 files through the folder
    {
        SessionDir sd(opts(dir, id, 3));
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(a, 6, 3)));
        sd.flush();
        int64_t t = 0;
        auto p = a; p.push_back(3);
        auto got = sd.fetch(p, {}, false, 0, t);
        check(got && got->stage_images.size() == 3 && got->stage_images[2].checkpoints.size() == 2,
              "split: every stage comes back with its deepest checkpoint and its floor");
    }
    // low RAM: a conversation written NOW from streamed sources (no image copy), then fetched as a mapped view
    {
        SessionDir sd(opts(dir, id));
        sd.open();
        const SavedConversation full = conv(tokens(130000, 2500), 9);
        SavedConversation meta = full;
        meta.kv.clear();
        meta.checkpoints = {full.checkpoints[1]};   // the engine passes the deepest only
        const std::vector<SessionKvSource> src = sources_of(full);
        size_t b = 0;
        std::string err;
        const size_t before = sd.files();
        check(sd.write_now(meta, src, {}, b, err) && sd.files() == before + 1, "write_now: written and indexed");
        int64_t t = 0;
        auto p = full.live.ids; p.push_back(1);
        auto got = sd.fetch(p, {}, false, 0, t);
        check(got && got->live.ids == full.live.ids && got->kv.size() == 1 && got->kv[0].k.external() &&
              got->kv[0].k == full.kv[0].k, "write_now: fetched back as a mapped view with the same K/V");
    }
    // P125t: a read refused by the RAM admission (limits.admit) is TRANSIENT: fetch answers nothing (the request
    // rereads its prompt) instead of re-taking the kept entry and being refused again forever, the file stays in
    // the folder, and a later turn with the admission open reads it back
    {
        const fs::path d5 = fs::temp_directory_path() / ("strata-sessiondir-refused-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d5);
        const auto r = tokens(500000, 2500);
        auto rp = r; rp.push_back(9);
        {
            SessionDir sd(opts(d5, id));
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(r, 17)));
            sd.flush();
        }
        std::atomic<bool> short_ram{true};
        SessionDir::Options o = opts(d5, id);
        o.limits.admit = [&](uint64_t, std::string& why) {
            if (short_ram) { why = "no RAM to spare (test)"; return false; }
            return true;
        };
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 1, "refused: the kept file is indexed");
        int64_t t = 0;
        const auto t0 = std::chrono::steady_clock::now();
        auto got = sd.fetch(rp, {}, false, 0, t);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check(!got.has_value() && t == 0, "refused: fetch returns nothing, the request rereads the prompt");
        check(ms < 5000.0, "refused: fetch returns instead of re-admitting the kept file forever");
        check(sd.files() == 1 && session_files(d5) == 1, "refused: the file is kept, not deleted as unreadable");
        short_ram = false;
        got = sd.fetch(rp, {}, false, 0, t);
        check(got && got->live.ids == r && t == (int64_t) r.size(), "kept for a later turn: the open admission reads it back");
        fs::remove_all(d5);
    }
    // F5 (Qwen4-35B-A3B on an M2 Max, 12-04): saved straight from the GPU, the same conversation + 1 turn reads it
    // back from disk, though an older, longer log of it matches first and is refused for RAM (the whole log, 290 MiB)
    {
        const fs::path d6 = fs::temp_directory_path() / ("strata-sessiondir-direct-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d6);
        auto count = [&](const char* ext) {
            size_t n = 0;
            for (const auto& e : fs::directory_iterator(d6)) n += e.path().extension() == ext;
            return n;
        };
        const auto q = tokens(600000, 4000);                      // the long text, "Reply OK", its answer
        auto turn = q; for (int32_t x : tokens(610000, 300)) turn.push_back(x);   // + the next question
        auto older_ids = turn; older_ids.push_back(7); older_ids.push_back(8);     // + its answer, a round before
        auto with_kv = [](SavedConversation c) { c.kv[0].k.resize(256 << 10, 3); return c; };
        SessionDir::Options o = opts(d6, id);
        o.append = true;
        o.log_format.chunk_bytes = 4096;
        std::atomic<bool> short_ram{false};
        o.limits.admit = [&](uint64_t need, std::string& why) {   // room for a mapped file's copies, not a whole log
            if (short_ram && need > (64u << 10)) { why = "no RAM to spare (test)"; return false; }
            return true;
        };
        SessionDir sd(o);
        sd.open();
        SavedConversation older = with_kv(conv(older_ids, 31));
        older.checkpoints = {head({turn.begin(), turn.end() - 5}, 32)};   // the previous round's checkpoint
        sd.write(std::make_shared<SavedConversation>(std::move(older)));
        sd.flush();
        check(count(kSessionLogExt) == 1, "direct: the previous round's longer copy is a log");
        short_ram = true;
        const SavedConversation full = with_kv(conv(q, 33));
        SavedConversation meta = full;
        meta.kv.clear();
        meta.checkpoints = {full.checkpoints[1]};
        size_t b = 0;
        std::string err;
        check(sd.write_now(meta, sources_of(full), {}, b, err) && count(".session") == 1 && sd.files() == 2,
              "direct: written straight from the GPU beside the older log");
        int64_t t = 0;
        auto got = sd.fetch(turn, {}, false, 0, t);
        check(got && got->live.ids == q && t == (int64_t) q.size() && got->kv[0].k.external(),
              "direct: the next turn reads the copy written straight from the GPU, mapped");
        check(sd.files() == 2 && count(kSessionLogExt) == 1, "direct: the refused log is kept for a later turn");
        short_ram = false;
        got = sd.fetch(turn, {}, false, 0, t);
        check(got && t == (int64_t) turn.size() - 5, "direct: with RAM back, the log's deeper checkpoint wins");
        fs::remove_all(d6);
    }
    // F5: the floors as the engine sets them - a request's own mapped read needs 512 MiB free beyond its copies,
    // a whole .sessionlog read and the background preload keep the 2560 MiB floor
    {
        const fs::path d7 = fs::temp_directory_path() / ("strata-sessiondir-floors-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d7);
        const uint64_t MiB = 1ull << 20;
        std::atomic<uint64_t> free_ram{600 * MiB};
        auto floor_of = [&](uint64_t floor) {
            return [&free_ram, floor](uint64_t need, std::string& why) {
                if (conversation_memory_admit(free_ram.load(), need, floor)) return true;
                why = "under the floor (test)";
                return false;
            };
        };
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options o = opts(d7, id);
        o.limits.admit = floor_of(2560 * MiB);
        o.limits.admit_mapped = floor_of(512 * MiB);
        o.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        auto heard = [&](const char* what) {
            std::lock_guard<std::mutex> g(said_mu);
            for (const auto& m : said) if (m.find(what) != std::string::npos) return true;
            return false;
        };
        const auto m = tokens(700000, 2000), l = tokens(710000, 2000);
        auto mp = m; mp.push_back(1);
        auto lp = l; lp.push_back(1);
        {
            SessionDir::Options w = o;
            w.append = false;
            SessionDir sd(w);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(m, 41)));   // a .session, read mapped
            sd.flush();
            w.append = true;
            SessionDir sl(w);
            sl.open();
            sl.write(std::make_shared<SavedConversation>(conv(l, 42)));   // a .sessionlog, its K/V read mapped too
            sl.flush();
        }
        SessionDir sd(o);
        sd.open();
        check(sd.files() == 2, "floors: a mapped file and a log");
        int64_t t = 0;
        free_ram = 400 * MiB;
        check(!sd.fetch(mp, {}, false, 0, t), "floors: a mapped request read is refused at 400 MiB free");
        free_ram = 600 * MiB;
        auto got = sd.fetch(mp, {}, false, 0, t);
        check(got && got->live.ids == m && got->kv[0].k.external(), "floors: a mapped request read is admitted at 600 MiB free");
        free_ram = 400 * MiB;
        check(!sd.fetch(lp, {}, false, 0, t), "floors: a .sessionlog request read is refused at 400 MiB free");
        free_ram = 600 * MiB;
        got = sd.fetch(lp, {}, false, 0, t);
        const SavedConversation lw = conv(l, 42);
        check(got && got->live.ids == l && got->kv[0].k.external() && got->kv[0].k == lw.kv[0].k &&
                  got->kv[0].v == lw.kv[0].v,
              "floors: a .sessionlog request read maps its K/V at 600 MiB free, the bytes as saved");
        {   // the preload keeps what it reads in RAM: the mapped file too keeps the 2560 MiB floor
            free_ram = 2500 * MiB;
            SessionDir::Options po = o;
            po.preload_bytes = 64 * MiB;
            po.preload_files = 4;
            SessionDir pd(po);
            pd.open();
            pd.start_preload();
            for (int i = 0; i < 500 && !heard("preload stopped"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(heard("preload stopped") && pd.take_preloaded().empty(), "floors: a preload is refused below 2560 MiB");
        }
        {
            free_ram = 3000 * MiB;
            SessionDir::Options po = o;
            po.preload_bytes = 64 * MiB;
            po.preload_files = 4;
            SessionDir pd(po);
            pd.open();
            pd.start_preload();
            std::vector<SavedConversation> pre;
            for (int i = 0; i < 500 && pre.size() < 2; ++i) {
                for (auto& x : pd.take_preloaded()) pre.push_back(std::move(x));
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check(pre.size() == 2, "floors: and preloads above it");
            bool log_owned = false;
            for (const auto& x : pre) if (x.live.ids == l) log_owned = !x.kv[0].k.external();
            check(log_owned, "floors: a preloaded .sessionlog is read into RAM");
        }
        fs::remove_all(d7);
    }
    // age: a file not written or resumed for max_age is deleted at open
    {
        SessionDir::Options o = opts(dir, id);
        SessionDir sd(o);
        sd.open();
        sd.write(std::make_shared<SavedConversation>(conv(tokens(170000, 2000), 14)));
        sd.flush();
        fs::path newest;
        for (const auto& e : fs::directory_iterator(dir))
            if (newest.empty() || fs::last_write_time(e.path()) > fs::last_write_time(newest)) newest = e.path();
        fs::last_write_time(newest, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8));
        const size_t n = session_files(dir);
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options aged = opts(dir, id);
        aged.max_age = std::chrono::hours(24 * 7);
        aged.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        SessionDir sd2(aged);
        sd2.open();
        check(session_files(dir) == n - 1 && !fs::exists(newest), "max_age: an 8-day-old file is deleted, the rest kept");
        {
            std::lock_guard<std::mutex> g(said_mu);
            bool named = false;
            for (const std::string& m : said)
                named |= m.find("age limit (7.0 days at most, 8.") != std::string::npos &&
                         m.find("days since last use") != std::string::npos;
            check(named, "max_age: the drop line names the age limit with its value and the file's age");
        }
    }
    // the server's notes: an event per write / read / deletion (with its reason) and the folder's state as JSON
    {
        std::vector<std::string> notes;
        std::mutex nm;
        SessionDir::Options o = opts(dir, id);
        o.event = [&](const std::string& m) { std::lock_guard<std::mutex> lk(nm); notes.push_back(m); };
        SessionDir sd(o);
        sd.open();
        const auto q = tokens(180000, 3000);
        sd.write(std::make_shared<SavedConversation>(conv(q, 15)));
        sd.flush();
        auto q2 = q; for (int32_t t : tokens(181000, 200)) q2.push_back(t);
        sd.write(std::make_shared<SavedConversation>(conv(q2, 16)));
        sd.flush();
        auto pq = q2; pq.push_back(1);
        int64_t t = 0;
        check(sd.fetch(pq, {}, false, 0, t).has_value(), "notes: fetch for the read event");
        std::lock_guard<std::mutex> lk(nm);
        auto has = [&](const char* a, const char* b = nullptr) {
            for (const auto& n : notes) if (n.find(a) != std::string::npos && (!b || n.find(b) != std::string::npos)) return true;
            return false;
        };
        check(has("sess_event=opened"), "notes: opened");
        check(has("sess_event=wrote sess_tokens=3000", "sess_why=background"), "notes: a background write");
        check(has("sess_event=deleted", "sess_why=superseded"), "notes: the older copy replaced");
        check(has("sess_event=read sess_tokens=3200", "sess_why=request"), "notes: a read for a request");
        const std::string& last = notes.back();
        check(last.rfind("sess_json={\"files\":", 0) == 0 && last.find(' ') == std::string::npos &&
              last.find("\"conversations\":[{\"tokens\":3200") != std::string::npos,
              "notes: the state JSON, most recent first, no spaces");
    }
    // supersedes(): the rules on their own
    {
        SessionPeek older;
        older.live.ids = tokens(1, 100);
        older.deepest.ids = tokens(1, 60);
        auto live = head(tokens(1, 150), 1);
        check(SessionDir::supersedes(live, {}, older), "supersedes: a continuation");
        auto other = head(tokens(5000, 150), 1);
        check(!SessionDir::supersedes(other, {}, older), "supersedes: not another conversation");
        auto rewrite = head(tokens(1, 80), 1); rewrite.ids.push_back(-1);
        check(SessionDir::supersedes(rewrite, {head(tokens(1, 60), 2)}, older), "supersedes: the deepest checkpoint held");
        SessionPeek shared_root;
        shared_root.live.ids = tokens(1, 30);
        shared_root.live.ids.push_back(-9);
        shared_root.deepest.ids = tokens(1, 20);
        check(!SessionDir::supersedes(head(tokens(1, 150), 1), {head(tokens(1, 60), 2)}, shared_root),
              "supersedes: a branch whose deepest checkpoint the newer chain does not hold is kept");
    }
    // 4q: a conversation the cache evicted before its file was written is taken back from the writer, not read again
    {
        const fs::path d2 = dir / "evicted";
        fs::create_directories(d2);
        const auto e = tokens(120000, 3000);
        auto ep = e; ep.push_back(5);
        int64_t t = 0;
        {   // queued (inside write_delay), the cache let go of it: taken whole (every checkpoint), never written
            SessionDir::Options slow = opts(d2, id);
            slow.write_delay = std::chrono::milliseconds(600000);
            SessionDir sd(slow);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(e, 6)));   // (no reference kept: evicted)
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "best_tokens sees a queued image");
            check(sd.best_tokens(ep, {}, true) == 0, "best_tokens: another steering mode does not match");
            auto got = sd.fetch(ep, {}, false, 0, t);
            check(got && got->live.ids == e && t == (int64_t) e.size(), "fetch: an evicted queued conversation is taken back");
            check(sd.best_tokens(ep, {}, false) == 0, "best_tokens: nothing once it was taken");
            check(got->checkpoints.size() == 2, "taken back whole, every checkpoint");
            check(!got->kv.empty() && got->kv[0].k.size() == 1006, "its K/V moved out");
            sd.flush();
            check(session_files(d2) == 0, "a conversation taken back from the queue is not written");
            // its deepest checkpoint matches a rewritten tail too
            sd.write(std::make_shared<SavedConversation>(conv(e, 6)));
            auto rw = std::vector<int32_t>(e.begin(), e.begin() + 2000); rw.push_back(-3);
            got = sd.fetch(rw, {}, false, 0, t);
            check(got && t == (int64_t) e.size() / 2, "an evicted queued conversation serves a rewritten tail from a checkpoint");
            check(!sd.fetch(ep, {}, false, 0, t), "taken once");
            // still held by the cache: left alone (the cache gives it), and still written
            auto held = std::make_shared<SavedConversation>(conv(e, 6));
            sd.write(held);
            check(!sd.fetch(ep, {}, false, 0, t), "a queued conversation the cache still holds is not taken");
            sd.flush();
            check(session_files(d2) == 1, "and its write goes on");
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "best_tokens sees a file");
            // a file at least as long beats nothing: a queued image only wins when it continues further
            check(!sd.fetch(ep, {}, false, (int64_t) e.size(), t), "not taken when the caller already has as much");
        }
        fs::remove_all(d2);
        fs::create_directories(d2);
        {   // being written, the cache let go of it: the write is cancelled and the conversation taken back
            std::atomic<bool> writing{false};
            SessionDir::Options moving = opts(d2, id);
            moving.write_block = [&] {
                writing = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            SessionDir sd(moving);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(conv(e, 7)));   // (evicted)
            while (!writing) std::this_thread::yield();
            const auto t0 = std::chrono::steady_clock::now();
            auto got = sd.fetch(ep, {}, false, 0, t);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(got && got->live.ids == e && got->checkpoints.size() == 2, "fetch: an evicted conversation being written is taken back");
            check(got->kv[0].k.size() == 1007, "the right image");
            check(ms < 1500.0, "within about one block");
            check(std::strcmp(progress().where.load(), "request") == 0, "fetch puts the stage back");
            sd.flush();
            const size_t n = std::distance(fs::directory_iterator(d2), fs::directory_iterator{});
            check(session_files(d2) == 0 && n == 0, "its write left no file");
        }
        fs::remove_all(d2);
    }
    {   // appending files (session_log.hpp): a conversation's next save extends its own file
        const fs::path d3 = fs::temp_directory_path() / ("strata-sessiondir-test-log-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d3);
        auto log_files = [&] {
            size_t n = 0;
            for (const auto& e : fs::directory_iterator(d3)) n += e.path().extension() == kSessionLogExt;
            return n;
        };
        // big enough for several chunks: a conversation's K/V grows with it, its start unchanged
        auto grown = [&](const std::vector<int32_t>& ids, uint8_t seed) {
            SavedConversation c = conv(ids, seed);
            c.kv[0].k.resize(ids.size() * 64);
            c.kv[0].k.visit(0, c.kv[0].k.size(), [&](uint8_t* p, size_t n, size_t at) {
                for (size_t i = 0; i < n; ++i) p[i] = uint8_t((at + i) * 131u >> 5);
                return true;
            });
            return c;
        };
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options lo = opts(d3, id);
        lo.append = true;
        lo.log_format.chunk_bytes = 4096;
        lo.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        auto heard = [&](const char* what) {
            std::lock_guard<std::mutex> g(said_mu);
            for (const auto& m : said) if (m.find(what) != std::string::npos) return true;
            return false;
        };
        {   // an old-format file in the folder is indexed, read, and replaced by the conversation's next save
            SessionDir::Options old = opts(d3, id);
            SessionDir sd(old);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(grown(b, 3)));
            sd.flush();
            check(session_files(d3) == 1 && log_files() == 0, "a v1 file, as an older engine left it");
        }
        {
            SessionDir sd(lo);
            sd.open();
            check(sd.files() == 1, "an old-format file is indexed beside the appending ones");
            auto bp = b; bp.push_back(5);
            int64_t t = 0;
            auto got = sd.fetch(bp, {}, false, 0, t);
            check(got && got->live.ids == b, "and read back");
            auto b2 = b; for (int32_t x : tokens(7000, 300)) b2.push_back(x);
            auto b2i = std::make_shared<SavedConversation>(grown(b2, 3));
            sd.write(b2i);
            sd.flush();
            check(session_files(d3) == 0 && log_files() == 1 && sd.files() == 1, "its next save is an appending file; the old one goes");
            check(sd.saved(b2i) == SessionDir::Saved::yes, "the image is on disk");

            auto ai = std::make_shared<SavedConversation>(grown(a, 1));
            sd.write(ai);
            sd.flush();
            check(log_files() == 2 && sd.files() == 2, "another conversation gets its own file");
            const fs::path a_file = [&] {
                for (const auto& e : fs::directory_iterator(d3)) {
                    SessionPeek pk; std::string err;
                    if (e.path().extension() == kSessionLogExt && session_log_peek(e.path().string(), id, pk, err) &&
                        pk.live.ids == a) return e.path();
                }
                return fs::path();
            }();
            const auto size1 = fs::file_size(a_file);
            auto a2i = std::make_shared<SavedConversation>(grown(a2v, 1));
            sd.write(a2i);
            sd.flush();
            check(log_files() == 2 && sd.files() == 2 && fs::exists(a_file), "the same conversation further on extends its file");
            check(heard("appended 4500 tokens"), "said as an append");
            check(fs::file_size(a_file) > size1 && fs::file_size(a_file) < size1 * 3 / 2, "by about what is new");
            check(sd.saved(a2i) == SessionDir::Saved::yes && sd.saved(ai) == SessionDir::Saved::yes,
                  "both the newer image and the one its file superseded count as saved");
            check(sd.saved(std::make_shared<SavedConversation>(grown(tokens(90000, 2000), 9))) == SessionDir::Saved::no,
                  "an image that was never written does not");
            auto prompt = a2v; prompt.push_back(77);
            got = sd.fetch(prompt, {}, false, 0, t);
            const SavedConversation want = grown(a2v, 1);
            check(got && got->live.ids == a2v && t == (int64_t) a2v.size() && got->kv[0].k == want.kv[0].k &&
                      !got->kv[0].k.external() && got->checkpoints.size() == 2, "fetch reads the extended file back whole");
            SessionDir::Options mo = lo;   // a request's mapped read: the appended chunks are several runs of one view
            mo.limits.admit_mapped = [](uint64_t, std::string&) { return true; };
            SessionDir md(mo);
            md.open();
            got = md.fetch(prompt, {}, false, 0, t);
            check(got && got->live.ids == a2v && got->kv[0].k.external() && got->kv[0].k == want.kv[0].k &&
                      got->kv[0].v == want.kv[0].v, "a mapped fetch of the extended file reads the same bytes");
            if (got) {
                ConversationBuffer copy = got->kv[0].k;
                copy.resize(copy.size() + 3);
                std::vector<uint8_t> x(want.kv[0].k.size()), y(x.size());
                check(!copy.external() && copy.read(x.data(), 0, x.size()) && want.kv[0].k.read(y.data(), 0, y.size()) &&
                          x == y, "resizing a several-run view copies every run");
            }
        }
        {   // a restart finds the appending files; a damaged one is removed like any unreadable file
            { std::ofstream bad(d3 / "deadbeefdeadbeef.sessionlog"); bad << "not a session log"; }
            SessionDir sd(lo);
            sd.open();
            check(sd.files() == 2 && log_files() == 2, "the folder is indexed again, the damaged file dropped");
            auto prompt = a2v; prompt.push_back(77);
            int64_t t = 0;
            auto got = sd.fetch(prompt, {}, false, 0, t);
            check(got && got->live.ids == a2v, "and its conversations come back");
        }
        {   // RAM is wanted: a queued write starts at once instead of after its delay
            SessionDir::Options slow = lo;
            slow.write_delay = std::chrono::milliseconds(600000);
            SessionDir sd(slow);
            sd.open();
            auto ci = std::make_shared<SavedConversation>(grown(tokens(200000, 3000), 7));
            sd.write(ci);
            check(sd.saved(ci) == SessionDir::Saved::queued, "a parked image waits out the delay");
            check(sd.expedite() == 0, "an image the cache still holds is not moved up by the orphans' call");
            check(sd.expedite(ci.get()) == 1, "moved up by name");
            for (int i = 0; i < 500 && sd.saved(ci) != SessionDir::Saved::yes; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(sd.saved(ci) == SessionDir::Saved::yes && log_files() == 3, "it is on disk without the delay");
            auto di = std::make_shared<SavedConversation>(grown(tokens(300000, 3000), 8));
            sd.write(di);
            di.reset();   // the cache let go of it: only the write queue holds it
            check(sd.expedite() == 1, "an image only the queue holds is moved up");
            for (int i = 0; i < 500 && sd.files() != 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(sd.files() == 4 && log_files() == 4, "and written");
        }
        fs::remove_all(d3);
    }
    // P125d: the exit save is bounded - flush_until ends at its deadline with writes left, drop_queued gives up on
    // them (the conversations stay saved from their last turn), and the shutdown after that waits for nothing
    {
        const fs::path d4 = fs::temp_directory_path() / ("strata-sessiondir-exit-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d4);
        {
            SessionDir::Options stall = opts(d4, id);
            std::atomic<bool> writing{false};
            stall.write_block = [&] {   // a write far slower than the exit budget
                writing = true;
                std::this_thread::sleep_for(std::chrono::seconds(2));
            };
            {
                SessionDir sd(stall);
                sd.open();
                sd.write(std::make_shared<SavedConversation>(conv(tokens(400000, 1500), 21)));   // the running one
                sd.write(std::make_shared<SavedConversation>(conv(tokens(410000, 1500), 22)));   // stays queued
                while (!writing) std::this_thread::yield();
                const auto t0 = std::chrono::steady_clock::now();
                const bool done = sd.flush_until(t0 + std::chrono::milliseconds(200), "exit");
                check(!done, "flush_until: false when the deadline passed with writes still queued");
                check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1),
                      "flush_until waits only until the deadline");
                sd.drop_queued();
            }   // the destructor: the cancelled write stops at its next block, no file of its own is published
            check(session_files(d4) == 0, "a dropped exit save leaves no partial files behind");
        }
        fs::remove_all(d4);
    }
    // the folder's cap holds on what the folder really takes on the disk: appending files that grow, files that are
    // not conversations (another engine's, a killed write's temporary one) - the least recently used conversations
    // go BEFORE a write that would cross it; a live conversation's file and one being written never go
    {
        const fs::path d6 = fs::temp_directory_path() / ("strata-sessiondir-cap-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d6);
        auto grown = [&](const std::vector<int32_t>& ids, uint8_t seed) {
            SavedConversation c = conv(ids, seed);
            c.kv[0].k.resize(ids.size() * 64);
            c.kv[0].k.visit(0, c.kv[0].k.size(), [&](uint8_t* p, size_t n, size_t at) {
                for (size_t i = 0; i < n; ++i) p[i] = uint8_t((at + i) * 131u >> 5 ^ seed);
                return true;
            });
            return c;
        };
        auto file_of = [&](const std::vector<int32_t>& ids) {
            for (const auto& e : fs::directory_iterator(d6)) {
                SessionPeek pk; std::string err;
                if (e.path().extension() == kSessionLogExt && session_log_peek(e.path().string(), id, pk, err) &&
                    pk.live.ids.size() >= ids.size() && std::equal(ids.begin(), ids.end(), pk.live.ids.begin()))
                    return e.path();
            }
            return fs::path();
        };
        SessionDir::Options lo = opts(d6, id);
        lo.append = true;
        lo.log_format.chunk_bytes = 4096;
        const auto c1 = tokens(600000, 4000), c2 = tokens(610000, 4000), c3 = tokens(620000, 4000);
        auto c3b = c3; for (int32_t t : tokens(630000, 4000)) c3b.push_back(t);   // c3 two turns on
        uint64_t one = 0;
        {   // three conversations, no cap to speak of
            SessionDir sd(lo);
            sd.open();
            for (const auto* c : {&c1, &c2, &c3}) {
                sd.write(std::make_shared<SavedConversation>(grown(*c, uint8_t(c->front() & 0x7f))));
                sd.flush();
            }
            check(sd.files() == 3 && sd.bytes() == folder_bytes(d6), "cap: bytes() is the folder on disk");
            one = folder_bytes(d6) / 3;
        }
        // another engine's leftovers: the removed q36 runtime's saves go at open (an earlier run's stray .tmp too: the
        // test below); any other file counts toward the cap
        { std::ofstream q(d6 / "q36-0123456789abcdef.q36log", std::ios::binary); q << std::string(100000, 'q'); }
        { std::ofstream o(d6 / "someone-elses.dat", std::ios::binary); o << std::string(one / 2, 't'); }
        {
            SessionDir::Options capped = lo;
            // room for the three files and the stray one, and half a file more
            capped.max_bytes = folder_bytes(d6) - 100000 + one / 2;
            uint64_t peak = 0;
            std::atomic<bool> watch{true};
            capped.write_block = [&] { if (watch) peak = std::max(peak, folder_bytes(d6)); };
            SessionDir sd(capped);
            sd.open();
            check(!fs::exists(d6 / "q36-0123456789abcdef.q36log"), "cap: a q36 save is deleted at open");
            check(sd.files() == 3, "cap: the folder fits, nothing evicted at open");
            // c3 grows by a whole file's worth: c1 (least recently used) goes before the append is written
            sd.write(std::make_shared<SavedConversation>(grown(c3b, uint8_t(c3.front() & 0x7f))));
            sd.flush();
            check(sd.files() == 2 && file_of(c1).empty() && !file_of(c2).empty() && !file_of(c3b).empty(),
                  "cap: an append crossing the cap evicts the least recently used conversation");
            check(folder_bytes(d6) <= capped.max_bytes, "cap: the folder on disk (stray file included) stays under it");
            check(peak <= capped.max_bytes, "cap: evicted before the write, never over the cap while writing");
            check(fs::exists(d6 / "someone-elses.dat"), "cap: a file that is not a conversation is never deleted");
            // a conversation bigger than the whole cap is refused, and evicts nothing for it
            std::vector<int32_t> huge = tokens(700000, 40000);
            sd.write(std::make_shared<SavedConversation>(grown(huge, 9)));
            sd.flush();
            check(sd.files() == 2 && file_of(huge).empty(), "cap: a write that cannot fit is refused, nothing evicted for it");
            watch = false;
        }
        fs::remove(d6 / "someone-elses.dat");
        // a live conversation's file (its turn saves' track still held) is never evicted; once its place lets go, it can be
        {
            SessionDir::Options capped = lo;
            capped.max_bytes = folder_bytes(d6) + one / 2;   // (c2 and c3b: room for half a file more)
            SessionDir sd(capped);
            sd.open();
            check(sd.files() == 2, "live: two files");
            // c2 (the older) is the conversation a slot holds: its turn save extends its file
            SavedConversation full = grown(c2, uint8_t(c2.front() & 0x7f));
            SavedConversation meta = full;
            meta.kv.clear();
            std::vector<SessionKvSource> src;
            for (const auto& k : full.kv) {
                SessionKvSource x;
                x.format = k.format; x.cells = k.cells; x.heads = k.heads; x.head_dim = k.head_dim;
                x.page_size = k.page_size; x.pooled_rows = k.pooled_rows; x.idx_dim = k.idx_dim;
                const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
                for (size_t i = 0; i < 5; ++i) x.sizes[i] = parts[i]->size();
                x.read = [parts](size_t part, size_t at, void* dst, size_t n) { return parts[part]->read(dst, at, n); };
                src.push_back(std::move(x));
            }
            auto turn = std::make_shared<SessionLogTurn>();
            turn->chunk_bytes = 4096;
            std::string err;
            check(session_log_capture(*turn, std::move(meta), src, {}, nullptr, false, err), "live: captured");
            auto track = std::make_shared<SessionTurnTrack>();
            SessionTurnJob job;
            job.turn = turn; job.track = track; job.seq = 1; job.base_seq = 0; job.label = "slot 0";
            sd.write_turn(std::move(job));
            sd.flush();
            const fs::path live_file = file_of(c2);
            check(!track->broken.load() && track->path == live_file.string() && sd.files() == 2, "live: its turn is saved");
            // c3b is touched last (resumed): c2's file is now the least recently used - but live
            int64_t t = 0;
            auto p3 = c3b; p3.push_back(1);
            check(sd.fetch(p3, {}, false, 0, t).has_value(), "live: c3b resumed");
            sd.write(std::make_shared<SavedConversation>(grown(tokens(640000, 4000), 11)));
            sd.flush();
            check(fs::exists(live_file) && file_of(c3b).empty() && sd.files() == 2,
                  "live: the cap passes over the live conversation's file and evicts the next least recently used");
            check(folder_bytes(d6) <= capped.max_bytes, "live: and holds");
            // a write that fits the cap only without the live file is refused - and evicts nothing for it
            const auto big = tokens(650000, 11000);   // (2.75 files: 3.5 with the live one, over the cap)
            sd.write(std::make_shared<SavedConversation>(grown(big, 12)));
            sd.flush();
            check(fs::exists(live_file) && file_of(big).empty() && !file_of(tokens(640000, 4000)).empty() && sd.files() == 2,
                  "live: never evicted for a write; the write is refused instead, the other file kept");
            track.reset();   // the slot moved on to another conversation
            sd.write(std::make_shared<SavedConversation>(grown(big, 12)));
            sd.flush();
            check(!fs::exists(live_file) && !file_of(big).empty(), "live: once let go, it is evicted like any other");
            check(folder_bytes(d6) <= capped.max_bytes, "live: the cap holds");
        }
        fs::remove_all(d6);
    }
    // the free-disk floor: the cap is held under the folder + the disk's free space less 16 GB kept free
    {
        const uint64_t G = 1000000000ull, GiB = 1ull << 30;
        // live 12-04: 1.9 TB disk, 4 GB free, 127 GB in the folder - the set 64 GiB cap is the smaller
        const SessionDirCap live = session_dir_cap(64 * GiB, true, 4 * G, 1900 * G, 127 * G);
        check(live.keep == 16 * G && live.bytes == 64 * GiB, "floor: the set cap while the disk allows it");
        const SessionDirCap tight = session_dir_cap(64 * GiB, true, 4 * G, 1900 * G, 40 * G);
        check(tight.bytes == 4 * G + 40 * G - 16 * G && tight.why().find("under --session-dir-gib") != std::string::npos,
              "floor: a full disk shrinks the cap to folder + free - 16 GB");
        const SessionDirCap aut = session_dir_cap(0, true, 185 * G, 1900 * G, 75 * G);
        check(aut.bytes == 185 * G + 75 * G - 16 * G, "floor: auto is the disk's");
        const SessionDirCap nr = session_dir_cap(64 * GiB, true, 4 * G, 1900 * G, 40 * G, 0);
        check(nr.keep == 0 && nr.bytes == 44 * G, "floor: --session-dir-no-reserve keeps nothing free");
        const SessionDirCap nr2 = session_dir_cap(64 * GiB, true, 500 * G, 1900 * G, 40 * G, 0);
        check(nr2.bytes == 64 * GiB, "floor: --session-dir-no-reserve still holds the set cap");
        const SessionDirCap full = session_dir_cap(64 * GiB, true, 2 * G, 100 * G, 10 * G);
        check(full.bytes == 0, "floor: a disk under the reserve keeps nothing in the folder");
        const SessionDirCap nd = session_dir_cap(0, false, 0, 0, 0);
        check(nd.bytes == 64 * GiB && !nd.why().empty(), "floor: without the disk's figures, 64 GiB");
        check(aut.why().find("free on disk") != std::string::npos, "floor: the log says what it came from");

        // through the folder: the disk fills up beside it, the cap shrinks and the least recently used go
        const fs::path d7 = fs::temp_directory_path() / ("strata-sessiondir-floor-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d7);
        // the disk as the folder sees it: `room` bytes for the folder and what is free beside it (the folder's writes
        // take from the free space, its deletions give back)
        std::atomic<uint64_t> room{1000 * G};
        std::vector<std::string> said;
        std::mutex said_mu;
        SessionDir::Options fo = opts(d7, id);
        fo.disk_space = [&](uint64_t& f, uint64_t& t) {
            const uint64_t in = folder_bytes(d7);
            f = room.load() > in ? room.load() - in : 0;
            t = 2000 * G;
            return true;
        };
        fo.keep_free_bytes = 0;   // (the scenario in plain bytes; the 16 GB rule itself is above)
        fo.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
        auto heard = [&](const char* w) {
            std::lock_guard<std::mutex> g(said_mu);
            for (const auto& m : said) if (m.find(w) != std::string::npos) return true;
            return false;
        };
        {
            SessionDir sd(fo);
            sd.open();
            check(heard("cap 68.7 GB = --session-dir-gib"), "floor: the effective cap is said at the start");
            for (int k = 0; k < 4; ++k) {
                sd.write(std::make_shared<SavedConversation>(conv(tokens(800000 + 10000 * k, 3000), uint8_t(30 + k))));
                sd.flush();
            }
            check(sd.files() == 4 && sd.cap_bytes() == 64 * GiB, "floor: four files, the set cap");
            const uint64_t four = folder_bytes(d7);
            // the disk fills: what is left beside the folder is under one file's worth
            room = four + four / 8;
            sd.write(std::make_shared<SavedConversation>(conv(tokens(900000, 3000), 40)));
            sd.flush();
            check(sd.cap_bytes() == four + four / 8 && folder_bytes(d7) <= sd.cap_bytes() && sd.files() == 4,
                  "floor: a full disk shrinks the cap; the least recently used goes for the new file");
            check(heard("(under --session-dir-gib)"), "floor: the moved cap is said");
            check(heard("size cap (") && heard("GB at most"), "floor: the size drop names the size cap with its value");
        }
        {   // the 16 GB reserve: the disk has 2 GB free beside the folder - the saves give way to it
            SessionDir::Options keep = fo;
            keep.keep_free_bytes = kDirKeepFree;
            room = folder_bytes(d7) + 2 * G;
            SessionDir sd(keep);
            sd.open();
            check(sd.cap_bytes() == 0 && sd.files() == 0, "floor: under the reserve, the folder empties");
            sd.write(std::make_shared<SavedConversation>(conv(tokens(910000, 3000), 41)));
            sd.flush();
            check(sd.files() == 0, "floor: and a write is skipped");
            room = 17 * G;   // space freed elsewhere: re-read at the next write
            sd.write(std::make_shared<SavedConversation>(conv(tokens(910000, 3000), 41)));
            sd.flush();
            check(sd.files() == 1 && sd.cap_bytes() == 1 * G, "floor: freed space is used again");
        }
        {   // --session-dir-no-reserve: the same disk, the whole of it for the saves
            SessionDir::Options nr = fo;
            nr.keep_free_bytes = 0;
            room = 2 * G;
            SessionDir sd(nr);
            sd.open();
            check(sd.cap_bytes() == 2 * G && sd.files() == 1, "floor: --session-dir-no-reserve keeps the files");
        }
        fs::remove_all(d7);
    }
    // mortars-restore-200k (the gate's long-ctx RCA): the folder's auto cap - the folder's bytes plus the disk's
    // free space less the reserve (kDirKeepFree on a production disk; a test-scale reserve here so the scenario
    // holds with small files) - evicted the older conversation's file for a newer, larger one whose save would
    // otherwise have left less than the reserve free.  The eviction gives the older file's bytes back, so free is
    // over the reserve again and after the restart the newer file is kept while the older one is gone: its request
    // re-reads from 0 (no restore line), the newer one restores.  Pinned end to end through the folder.
    {
        const fs::path d8 = fs::temp_directory_path() / ("strata-sessiondir-mortars-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d8);
        auto grown = [&](const std::vector<int32_t>& ids, uint8_t seed) {
            SavedConversation c = conv(ids, seed);
            c.kv[0].k.resize(ids.size() * 64);
            c.kv[0].k.visit(0, c.kv[0].k.size(), [&](uint8_t* p, size_t n, size_t at) {
                for (size_t i = 0; i < n; ++i) p[i] = uint8_t((at + i) * 131u >> 5 ^ seed);
                return true;
            });
            return c;
        };
        auto file_of = [&](const std::vector<int32_t>& ids) {
            for (const auto& e : fs::directory_iterator(d8)) {
                SessionPeek pk; std::string err;
                if (e.path().extension() == kSessionLogExt && session_log_peek(e.path().string(), id, pk, err) &&
                    pk.live.ids.size() >= ids.size() && std::equal(ids.begin(), ids.end(), pk.live.ids.begin()))
                    return e.path();
            }
            return fs::path();
        };
        SessionDir::Options lo = opts(d8, id);
        lo.append = true;
        lo.log_format.chunk_bytes = 4096;
        const uint64_t keep = 4000000ull;   // the reserve at test scale (mortars: kDirKeepFree, 16 GB)
        std::atomic<uint64_t> room{0};
        lo.disk_space = [&](uint64_t& f, uint64_t& t) {
            const uint64_t in = folder_bytes(d8);
            f = room.load() > in ? room.load() - in : 0;
            t = 10000000000ull;
            return true;
        };
        lo.keep_free_bytes = keep;
        const auto a_ids = tokens(800000, 8000);            // the 200K conversation (test scale)
        const auto b_ids = tokens(810000, 8000);            // the 1M conversation, turn 1
        auto b_grown = b_ids;
        for (int32_t t : tokens(820000, 60000)) b_grown.push_back(t);   // its growth (the needle save's delta)

        uint64_t a_size = 0, b1_size = 0, dsize = 0;
        {   // calibrate: with plenty of room, measure the older file, the newer's turn-1 file and the growth's delta
            room = 10000000000ull;
            SessionDir sd(lo);
            sd.open();
            sd.write(std::make_shared<SavedConversation>(grown(a_ids, 1)));
            sd.flush();
            a_size = folder_bytes(d8);
            sd.write(std::make_shared<SavedConversation>(grown(b_ids, 2)));
            sd.flush();
            b1_size = folder_bytes(d8) - a_size;
            sd.write(std::make_shared<SavedConversation>(grown(b_grown, 2)));
            sd.flush();
            dsize = folder_bytes(d8) - a_size - b1_size;   // what B's growth added to its file
            check(a_size > 0 && b1_size > 0 && dsize > a_size,
                  "mortars: the calibration sized the files (the growth's delta past the older file)");
        }
        fs::remove_all(d8);
        fs::create_directories(d8);
        {   // the run: free sits in the eviction window, B's growth evicts A and lands; the restart keeps B
            // room chosen so free before B's growth is dsize + keep - a_size/2, the middle of the window
            // [dsize + keep - a_size, dsize + keep), where free = room - a_size - b1_size
            room = a_size + b1_size + (dsize + keep - a_size / 2);
            SessionDir sd(lo);
            sd.open();
            check(sd.files() == 0, "mortars: the folder starts empty");
            sd.write(std::make_shared<SavedConversation>(grown(a_ids, 1)));
            sd.flush();
            sd.write(std::make_shared<SavedConversation>(grown(b_ids, 2)));
            sd.flush();
            check(sd.files() == 2 && !file_of(a_ids).empty() && !file_of(b_ids).empty(),
                  "mortars: both conversations saved before the growth");
            sd.write(std::make_shared<SavedConversation>(grown(b_grown, 2)));
            sd.flush();
            check(file_of(a_ids).empty() && !file_of(b_grown).empty(),
                  "mortars: the growth's save evicted the least recently used older conversation and landed");
            check(folder_bytes(d8) <= sd.cap_bytes(), "mortars: the folder stays under the cap");
            // the restart: free is back over the reserve (the eviction gave A's bytes back), so the folder is kept
            {
                SessionDir sd2(lo);
                sd2.open();
                check(sd2.files() == 1 && !file_of(b_grown).empty() && file_of(a_ids).empty(),
                      "mortars: after the restart the newer file is kept, the older one gone");
                std::vector<int32_t> prompt_a = a_ids; prompt_a.push_back(999999);   // A's request continues A
                std::vector<int32_t> prompt_b = b_grown; prompt_b.push_back(999998);
                int64_t t = 0;
                check(!sd2.fetch(prompt_a, {}, false, 0, t), "mortars: the evicted conversation is not restorable");
                int64_t tb = 0;
                auto got = sd2.fetch(prompt_b, {}, false, 0, tb);
                check(got.has_value() && tb == (int64_t) b_grown.size(),
                      "mortars: the newer conversation restores from its file");
            }
        }
        fs::remove_all(d8);
    }
    // F10 (parallel restores): the folder's reader pool - submit_fetch / take_fetch_job / fetch_loop - pre-reads
    // returning conversations' files together while the serve loop is elsewhere, and a request takes its result at
    // its fetch site.  The bytes are the ones fetch() would have read: the same match, the same read_file.
    {
        // no pool (fetch_threads 0): submit_fetch is a no-op and fetch() reads inline, exactly as before
        const fs::path d5 = fs::temp_directory_path() / ("strata-sessiondir-f10-nopool-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d5);
        {
            SessionDir::Options o = opts(d5, id);
            o.fetch_threads = 0;
            SessionDir sd(o);
            sd.open();
            auto ids = tokens(500000, 300);
            sd.write(std::make_shared<SavedConversation>(conv(ids, 1)));
            sd.flush();
            check(sd.submit_fetch(ids, false) == nullptr, "no pool: submit_fetch does nothing");
            int64_t t = 0;
            auto got = sd.fetch(ids, {}, false, 0, t);
            check(got && got->live.ids == ids, "no pool: fetch() still reads inline");
        }
        fs::remove_all(d5);

        // prefetch_ids: a request line's tokens and steering mode, mirroring the serve loop's own GEN/BGEN parsing
        {
            std::vector<int32_t> ids;
            int cvec = 1;
            check(SessionDir::prefetch_ids("GEN 100 1,2,3", ids, cvec) && cvec == 1 &&
                      ids.size() == 3 && ids[0] == 1 && ids[2] == 3,
                  "GEN: comma-separated ids, cvec defaults to 1");
            check(SessionDir::prefetch_ids("GEN 100 cvec=0 temperature=0.7 5 6 7", ids, cvec) && cvec == 0 &&
                      ids.size() == 3 && ids[0] == 5 && ids[2] == 7,
                  "GEN: cvec=0 key, space-separated ids after the keys");
            check(SessionDir::prefetch_ids("BGEN 2 100 cvec=1 9,8", ids, cvec) && cvec == 1 &&
                      ids.size() == 2 && ids[0] == 9 && ids[1] == 8,
                  "BGEN: the slot is skipped, ids parsed");
            check(SessionDir::prefetch_ids("\x02" "BGEN 1 100 4,5", ids, cvec) && ids.size() == 2 && ids[0] == 4,
                  "BGEN behind a slot-admit mark");
            check(!SessionDir::prefetch_ids("GENI 100 /emb/f 1,2", ids, cvec), "GENI: not pre-read");
            check(!SessionDir::prefetch_ids("BGENI 1 /emb/f 1,2", ids, cvec), "BGENI: not pre-read");
            check(!SessionDir::prefetch_ids("STOP", ids, cvec), "a command line is not a request");
            check(!SessionDir::prefetch_ids("GEN 100 cvec=0", ids, cvec), "no ids: not pre-read");
            check(!SessionDir::prefetch_ids("GEN 100 1,abc", ids, cvec), "a non-numeric id: not pre-read");
            check(!SessionDir::prefetch_ids("GEN 100 4294967296", ids, cvec), "an id past int32: not pre-read");
        }

        // the pool reads several files at once (up to fetch_threads) and each pre-read returns its own conversation
        const fs::path d6 = fs::temp_directory_path() / ("strata-sessiondir-f10-pool-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d6);
        {
            const int N = 4;
            SessionDir::Options o = opts(d6, id);
            o.fetch_threads = N;
            std::atomic<int> inside{0}, max_inside{0};
            o.read_block = [&](const std::string&, bool begin) {
                if (begin) {
                    const int c = ++inside;
                    int m = max_inside.load();
                    while (c > m && !max_inside.compare_exchange_weak(m, c)) {}
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // widen the overlap window
                } else {
                    --inside;
                }
            };
            SessionDir sd(o);
            sd.open();
            std::vector<std::vector<int32_t>> convs;
            for (int i = 0; i < 6; ++i) {
                auto ids = tokens(600000 + i * 1000, 500);
                sd.write(std::make_shared<SavedConversation>(conv(ids, uint8_t(i + 1))));
                convs.push_back(ids);
            }
            sd.flush();
            std::vector<FetchJobPtr> jobs;
            for (auto& ids : convs) jobs.push_back(sd.submit_fetch(ids, false));
            for (auto& j : jobs) j->wait();
            check(max_inside.load() == N, "the pool reads up to fetch_threads files at once");
            for (size_t i = 0; i < jobs.size(); ++i)
                check(jobs[i]->image && jobs[i]->image->live.ids == convs[i], "each pre-read returns its own conversation");
        }
        fs::remove_all(d6);

        // take_fetch_job: a settled job is taken at once; an older unclaimed job is dropped; a pending one is
        // claimed and stays for a pool thread to read.  A gate holds the single reader on a blocker job so the
        // takes below see the queue exactly as submitted.
        const fs::path d7 = fs::temp_directory_path() / ("strata-sessiondir-f10-take-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d7);
        {
            SessionDir::Options o = opts(d7, id);
            o.fetch_threads = 1;
            std::atomic<bool> gate{false}, reading{false};
            o.read_block = [&](const std::string&, bool begin) {
                if (begin) {
                    reading = true;
                    for (int i = 0; i < 5000 && !gate.load(); ++i)   // the blocker holds the only reader
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            };
            SessionDir sd(o);
            sd.open();
            auto blocker = tokens(700000, 200);
            auto ids_a = tokens(710000, 300);
            auto ids_b = tokens(720000, 400);
            sd.write(std::make_shared<SavedConversation>(conv(blocker, 1)));
            sd.write(std::make_shared<SavedConversation>(conv(ids_a, 2)));
            sd.write(std::make_shared<SavedConversation>(conv(ids_b, 3)));
            sd.flush();
            auto jx = sd.submit_fetch(blocker, false);   // the reader takes this and blocks on the gate
            auto ja = sd.submit_fetch(ids_a, false);
            auto jb = sd.submit_fetch(ids_b, false);
            for (int i = 0; i < 5000 && !reading.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            check(reading.load(), "the reader took the blocker job");
            check(sd.take_fetch_job(blocker, false) == jx, "a job a pool thread is reading is claimed by its request");
            auto tb = sd.take_fetch_job(ids_b, false);
            check(tb == jb, "take_fetch_job returns the matching job");
            check(sd.take_fetch_job(ids_a, false) == nullptr, "the older unclaimed job was dropped");
            gate = true;                                 // let the reader finish the blocker, then take B
            tb->wait();
            check(tb->image && tb->image->live.ids == ids_b, "the claimed job read its conversation");
            check(jx->ready(), "the blocker job settled");
            jx->wait();
            check(jx->image && jx->image->live.ids == blocker, "the in-flight claimed job carries its read");
        }
        fs::remove_all(d7);

        // a pre-read never takes a conversation back from the writer (only the writer holds it): the job settles
        // empty and the request's inline fetch takes it back, so a request that never arrives loses nothing
        const fs::path d9 = fs::temp_directory_path() / ("strata-sessiondir-f10-noback-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d9);
        {
            SessionDir::Options o = opts(d9, id);
            o.fetch_threads = 1;
            o.write_delay = std::chrono::milliseconds(600000);
            SessionDir sd(o);
            sd.open();
            const auto e = tokens(900000, 500);
            auto ep = e; ep.push_back(5);                                // its next turn
            sd.write(std::make_shared<SavedConversation>(conv(e, 4)));   // queued, the cache let go of it
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "prefetch: the queued write is matched");
            auto j = sd.submit_fetch(ep, false);
            j->wait();
            check(!j->image, "prefetch: an image only the writer holds is not taken back");
            check(sd.best_tokens(ep, {}, false) == (int64_t) e.size(), "prefetch: the queued write is still there");
            int64_t t = 0;
            bool ram = false;
            auto got = sd.fetch(ep, {}, false, 0, t, &ram);
            check(got && got->live.ids == e && ram, "the request's inline fetch takes it back");
        }
        fs::remove_all(d9);

        // a job a pool thread settled before its request came is kept for that request (take_fetch_job finds it)
        const fs::path d8 = fs::temp_directory_path() / ("strata-sessiondir-f10-ready-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d8);
        {
            SessionDir::Options o = opts(d8, id);
            o.fetch_threads = 1;
            SessionDir sd(o);
            sd.open();
            auto ids = tokens(800000, 300);
            sd.write(std::make_shared<SavedConversation>(conv(ids, 1)));
            sd.flush();
            auto j = sd.submit_fetch(ids, false);
            j->wait();                                   // the pool thread reads and settles it (untaken: kept)
            for (int i = 0; i < 5000 && sd.fetch_jobs() != 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            auto t = sd.take_fetch_job(ids, false);
            check(t == j, "a settled job is taken by its request");
            check(t->ready() && t->image && t->image->live.ids == ids, "the settled job carries the result");
        }
        fs::remove_all(d8);

        // (rc2c-nits-141 A3) a request that TOOK its pre-read is not a request that went by with none.  The old
        // request_passed could not see the job it had taken (settled and taken: gone from every list), so it
        // recorded a passed_ key for it - and that key suppressed the NEXT pre-read of the same ids, leaving the
        // following request to read its conversation inline.  take_fetch_job now notes the take; request_passed
        // consumes the note and records nothing.
        const fs::path dA3 = fs::temp_directory_path() / ("strata-sessiondir-f10-took-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dA3);
        {
            SessionDir::Options o = opts(dA3, id);
            o.fetch_threads = 1;
            SessionDir sd(o);
            sd.open();
            auto ids = tokens(810000, 300);
            sd.write(std::make_shared<SavedConversation>(conv(ids, 1)));
            sd.flush();
            auto j = sd.submit_pre_read(ids, false);
            check(j != nullptr, "A3: the reader's pre-read is started");
            j->wait();                                   // settled and untaken: kept for the request
            for (int i = 0; i < 5000 && sd.fetch_jobs() != 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            auto t = sd.take_fetch_job(ids, false);
            check(t == j, "A3: the request takes its pre-read");
            sd.request_passed(ids, false);               // the request has its state now
            auto next = sd.submit_pre_read(ids, false);  // the next request's pre-read of the same ids
            check(next != nullptr, "A3: a request that took its pre-read does not suppress the next one");
            if (next != nullptr) next->wait();
        }
        fs::remove_all(dA3);
    }
    // stall-disk-wait: the fetch-site gate's contract.  The serve loop skips the folder's reader pool and the read
    // when best_tokens(ids) <= beat (fetch_run only takes an entry deeper than beat, and best_tokens is the same
    // in-memory match): a request that needs no saved conversation never waits for the folder's I/O.
    {
        const fs::path dg = dir / "gate";
        fs::create_directories(dg);
        {
            SessionDir sd(opts(dg, id));
            sd.open();
            const auto saved = tokens(400000, 500);
            sd.write(std::make_shared<SavedConversation>(conv(saved, 1)));
            sd.flush();
            // a new chat: its ids continue no saved conversation - best_tokens 0, so the gate (best_tokens > beat,
            // beat >= 0) skips, and fetch() at any beat returns nothing (no file read, no queue wait)
            const auto fresh = tokens(410000, 56);
            check(sd.best_tokens(fresh, {}, false) == 0, "gate: a new chat matches nothing");
            int64_t t = 0;
            check(!sd.fetch(fresh, {}, false, 0, t), "gate: fetch returns nothing for a new chat");
            // a returning conversation: its next turn's ids match the saved file - best_tokens > 0, the gate
            // proceeds, and fetch() at a beat below it returns the conversation
            auto back = saved;
            back.push_back(7);
            check(sd.best_tokens(back, {}, false) == (int64_t) saved.size(), "gate: a returning conversation matches");
            auto got = sd.fetch(back, {}, false, 0, t);
            check(got && got->live.ids == saved, "gate: fetch returns the saved conversation below its beat");
            // the gate proceeds exactly when best_tokens > beat: at beat == best_tokens there is nothing to do
            check(!sd.fetch(back, {}, false, (int64_t) saved.size(), t), "gate: fetch returns nothing at beat == best_tokens");
        }
        fs::remove_all(dg);
    }
    {   // a stray temporary file an earlier run's interrupted write left goes at open: counted toward the cap otherwise
        const fs::path dt = fs::temp_directory_path() / ("strata-sessiondir-tmp-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dt);
        { std::ofstream(dt / ".0123456789abcdef.session.deadbeef.tmp") << std::string(4096, 'x'); }
        { std::ofstream(dt / "keep.txt") << "x"; }   // (not ours: counted, never deleted)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        {
            SessionDir sd(opts(dt, id));
            sd.open();
        }
        check(!fs::exists(dt / ".0123456789abcdef.session.deadbeef.tmp"), "open: a stray .tmp of an earlier run is deleted");
        check(fs::exists(dt / "keep.txt"), "open: another file in the folder stays");
        fs::remove_all(dt);
    }
    {   // evict-skip-saved: already_saved / land_turn - the "already saved at N tokens: no write" decision
        const fs::path de = fs::temp_directory_path() / ("strata-sessiondir-evictskip-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(de);
        {
            SessionDir sd(opts(de, id));
            sd.open();
            const auto ids = tokens(200000, 500);
            auto longer = ids; longer.push_back(1); longer.push_back(2);
            const auto shorter = std::vector<int32_t>(ids.begin(), ids.begin() + 400);
            const auto other = tokens(300000, 500);

            // nothing saved yet: already_saved is false for any ids
            auto track = std::make_shared<SessionTurnTrack>();
            check(!sd.already_saved(track, ids, {}, false), "already_saved: nothing saved yet");
            check(!sd.already_saved(nullptr, ids, {}, false), "already_saved: null track, nothing saved");

            // write the conversation (as a park would: via write so it lands in the folder)
            sd.write(std::make_shared<SavedConversation>(conv(ids, 1)));
            sd.flush();
            check(sd.files() == 1, "write: the conversation is in the folder");

            // same length, same ids: already_saved is true -> skip the write (null track: check all entries)
            check(sd.already_saved(nullptr, ids, {}, false), "already_saved: same ids, same length -> skip");
            // longer: the conversation changed since the last save -> write
            check(!sd.already_saved(nullptr, longer, {}, false), "already_saved: longer -> write");
            // shorter: rewound -> write
            check(!sd.already_saved(nullptr, shorter, {}, false), "already_saved: shorter -> write");
            // different identity (different ids): write
            check(!sd.already_saved(nullptr, other, {}, false), "already_saved: different ids -> write");
            // different steering mode: write
            check(!sd.already_saved(nullptr, ids, {}, true), "already_saved: different cvec -> write");

            // land_turn: no job queued -> false
            check(!sd.land_turn(track), "land_turn: no job queued -> false");
            check(!sd.land_turn(nullptr), "land_turn: null track -> false");

            // a queued turn job -> land_turn true.  The folder is NOT opened, so no writer thread runs and the job
            // stays queued (deterministic); the destructor joins nothing (no thread was started).  That the
            // handover's cancel then leaves it is turn_save_test's (a real capture lands there)
            {
                SessionDir sd2(opts(de, id));
                auto turn = std::make_shared<SessionLogTurn>();
                turn->meta.live.ids = ids;
                turn->meta.cvec = false;
                auto trk = std::make_shared<SessionTurnTrack>();
                SessionTurnJob job;
                job.turn = turn;
                job.track = trk;
                job.seq = 1;
                job.base_seq = 0;
                job.label = "inflight";
                sd2.write_turn(std::move(job));
                check(sd2.land_turn(trk), "land_turn: a queued job -> true (skip the redundant write)");
                auto trk2 = std::make_shared<SessionTurnTrack>();
                check(!sd2.land_turn(trk2), "land_turn: a different track's job -> false");
            }
        }
        fs::remove_all(de);
    }
    {   // save-race-followups (a): turn_save_ahead - the wait's look without the waiting (the serve
        // loop checks it per request per turn: the wait is the request's state, not a block of it).
        // A queued turn save is what a request continuing it deeper waits for; `beat` is the floor, and
        // ids the save does not continue are not waited for.  (A save that lands, fails or waits out
        // its delay: turn_save_test, where the writer is real.)
        const fs::path da = fs::temp_directory_path() / ("strata-sessiondir-ahead-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(da);
        {
            // not opened: no writer thread, the job stays queued (as the land_turn test's stays)
            SessionDir sd(opts(da, id));
            const auto ids = tokens(250000, 500);
            auto next = ids; next.push_back(7);
            check(sd.turn_save_ahead(next, {}, false, 0) == 0, "ahead: nothing queued, nothing to wait for");
            auto turn = std::make_shared<SessionLogTurn>();
            turn->meta.live.ids = ids;
            turn->meta.cvec = false;
            auto trk = std::make_shared<SessionTurnTrack>();
            SessionTurnJob job;
            job.turn = turn;
            job.track = trk;
            job.seq = 1;
            job.base_seq = 0;
            job.label = "ahead";
            sd.write_turn(std::move(job));
            check(sd.turn_save_ahead(next, {}, false, 0) == 500, "ahead: a queued save is what a continuing request waits for");
            check(sd.turn_save_ahead(next, {}, false, 500) == 0, "ahead: a save no deeper than what is held is not waited for");
            const auto other = tokens(260000, 500);
            check(sd.turn_save_ahead(other, {}, false, 0) == 0, "ahead: ids the save does not continue are not waited for");
        }
        fs::remove_all(da);
    }
    fs::remove_all(dir);
    std::printf("session_dir_test: %d checks passed\n", checks);
    return 0;
}
