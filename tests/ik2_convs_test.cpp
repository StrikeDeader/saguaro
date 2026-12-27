// The serve loop's kept conversations and their folder (src/ik2/ik2_convs.hpp, bl12): the round trip through
// the file, ram -> writing -> folder (the trim submits, the drain applies "went to the folder"), unpark while
// a write is in flight (the claim, the payload still in RAM), trim while a write is in flight (the entry is
// no longer counted, the trim moves on), the synchronous write over the held cap, and the engine end's
// save_all.  Pure C++, no CUDA, no engine: tiny payloads, the writer's own thread, total under 5 s.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ik2_convs.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using ik2::convs::Conv;
using ik2::convs::ConvOpts;
using ik2::convs::ConvPayload;
using ik2::convs::Table;

namespace {

// Poll `f` once a millisecond until it is true or `limit` seconds pass: the writer thread's beats, never a
// fixed sleep that would flake on a loaded machine.
template <class F>
bool within(double limit_s, F f) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!f()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// A log collector that is safe from both threads (the engine's say may fire on the writer's thread too:
// BgWriter's own lines do).
struct Lines {
    mutable std::mutex mu;
    mutable std::vector<std::string> v;
    void operator()(const std::string& s) const {
        std::lock_guard<std::mutex> lk(mu);
        v.push_back(s);
    }
    bool has(const char* what) const {
        std::lock_guard<std::mutex> lk(mu);
        for (const std::string& s : v)
            if (s.find(what) != std::string::npos) return true;
        return false;
    }
};

ConvOpts opts_for(const std::string& dir) {
    ConvOpts o;
    o.dir = dir;
    o.ident = "ik2_convs_test|1|f16|1|8|16|0|v1";
    o.snap_h = 0;      // the snapshots' h stays empty: the read checks it against this
    o.n_visits = 1;    // one visit without a window, its rows below
    o.slot_min = 1;    // every conversation here is worth saving
    o.slot_cap = (uint64_t) 64 << 30;
    o.keep_n = 0;      // nothing kept: the first trim sends the least recent away
    o.keep_gb = 8.0;
    o.bg = true;
    return o;
}

// A kept conversation: `n` tokens, two snapshots (the second with logits), one visit's rows.
Conv make_conv(std::vector<int> hist, uint64_t used) {
    Conv cv;
    cv.hist = std::move(hist);
    cv.sig.assign(cv.hist.size(), 0);
    cv.payload = std::make_shared<ConvPayload>();
    ConvPayload& pl = *cv.payload;
    pl.snaps.push_back({});
    pl.snaps[0].pos = 2;
    pl.snaps.push_back({});
    pl.snaps[1].pos = (int) cv.hist.size();
    pl.snaps[1].last.push_back(0.5f);
    pl.fk.assign(1, std::vector<uint8_t>(8, 1));
    pl.fv.assign(1, std::vector<uint8_t>(8, 2));
    cv.used = used;
    return cv;
}

// Drain until the table stops holding a background write's result (or `limit` seconds pass).
template <class T>
bool drained(T& tbl, double limit_s = 5.0) {
    return within(limit_s, [&] {
        tbl.drain();   // (announcing: the "went to the folder" line is part of the path under test)
        for (const auto& cv : tbl.parked)
            if (cv.writing) return false;
        return true;
    });
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::current_path() / "ik2_convs_test_folder";
    fs::remove_all(dir);
    assert(fs::create_directories(dir));

    // 1. the round trip: write_conv_file then read_conv (head and whole) gives the same bytes back, and the
    //    previous file goes with the rename (its shorter self)
    {
        Lines lines;
        ConvOpts o = opts_for(dir.string());
        Conv cv = make_conv({1, 2, 3, 4, 5, 6, 7, 8}, 1);
        std::atomic<bool> none{false};
        assert(ik2::convs::write_conv_file(o, cv.hist, cv.sig, *cv.payload, "", none));
        const std::string path = ik2::convs::conv_path(o.dir, cv.hist);
        assert(fs::exists(path));
        Conv back;
        assert(ik2::convs::read_conv(o, path, back, false));
        assert(back.hist == cv.hist && back.sig == cv.sig);
        assert(back.points.size() == 2 && back.points[0].first == 2 && !back.points[0].second);
        assert(back.points[1].first == 8 && back.points[1].second);
        assert(back.payload->snaps.size() == 2 && back.payload->snaps[1].last.size() == 1);
        assert(back.payload->fk == cv.payload->fk && back.payload->fv == cv.payload->fv);
        assert(back.loaded && !back.dirty && back.file == path);
        Conv head;
        assert(ik2::convs::read_conv(o, path, head, true));   // (the head: what a request is matched against)
        assert(head.hist == cv.hist && head.points.size() == 2 && !head.loaded && !head.payload);
        // (the shorter self: an older file of the same conversation goes after the rename)
        const std::string older = (dir / "conv-older-self.ik2c").string();
        {
            FILE* f = std::fopen(older.c_str(), "wb");
            assert(f);
            std::fwrite("x", 1, 1, f);
            std::fclose(f);
        }
        Conv cv2 = cv;
        cv2.file = older;
        assert(ik2::convs::write_conv_file(o, cv2.hist, cv2.sig, *cv2.payload, older, none));
        assert(!fs::exists(older));
        // (a cancelled write leaves nothing behind: no file, no temporary)
        std::atomic<bool> cancel{true};
        assert(!ik2::convs::write_conv_file(o, cv.hist, cv.sig, *cv.payload, "", cancel));
        assert(!fs::exists(path + ".tmp"));
        fs::remove(path);
        (void) lines;
    }

    // 2. ram -> writing -> folder: the trim submits the LRU conversation (it becomes 'writing', its payload
    //    stays in RAM), the drain applies the success path - the points, the payload cleared, loaded = false,
    //    "went to the folder" - and the file reads back
    {
        Lines lines;
        Table tbl(opts_for(dir.string()), [&lines](const std::string& s) { lines(s); });
        assert(tbl.on());
        tbl.parked.push_back(make_conv({10, 11, 12, 13, 14, 15, 16, 17}, 1));
        tbl.trim_parked();
        assert(tbl.parked.size() == 1);
        assert(tbl.parked[0].writing && tbl.parked[0].loaded && tbl.parked[0].payload);   // (on its way)
        assert(drained(tbl));
        assert(!tbl.parked[0].writing && !tbl.parked[0].loaded && !tbl.parked[0].payload);
        assert(tbl.parked[0].points.size() == 2 && tbl.parked[0].points[1].second);
        assert(!tbl.parked[0].dirty && !tbl.parked[0].file.empty());
        assert(fs::exists(tbl.parked[0].file));
        assert(lines.has("went to the folder"));
        Conv back;
        assert(ik2::convs::read_conv(tbl.opts(), tbl.parked[0].file, back, false));
        assert(back.hist == tbl.parked[0].hist && back.payload->fk[0] == std::vector<uint8_t>(8, 1));
    }

    // 3. unpark while writing: the claim drops or stops the write and waits for it; the payload is in RAM
    //    either way (no read), and a write that had finished ok leaves the file complete
    {
        Lines lines;
        Table tbl(opts_for(dir.string()), [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({20, 21, 22, 23, 24, 25, 26, 27}, 1));
        tbl.trim_parked();
        assert(tbl.parked[0].writing);
        const bool complete = tbl.claim_writing(tbl.parked[0]);
        assert(!tbl.parked[0].writing);
        assert(tbl.parked[0].loaded && tbl.parked[0].payload);   // (the rows are still here: unpark uses them)
        assert(!tbl.claim_writing(tbl.parked[0]));               // (claimed once: it stands down)
        if (complete) {   // (the write had finished ok before the claim: the file is it)
            assert(!tbl.parked[0].dirty);
            Conv back;
            assert(ik2::convs::read_conv(tbl.opts(), tbl.parked[0].file, back, false));
            assert(back.hist == tbl.parked[0].hist);
        } else {   // (dropped or cancelled: the payload in RAM is all there is - and it is whole)
            assert(tbl.parked[0].payload->fk.size() == 1);
        }
        assert(drained(tbl));   // (a claimed write reports nothing: the drain has nothing to apply)
        assert(tbl.parked.size() == 1 && tbl.parked[0].loaded);
        (void) lines;
    }

    // 4. trim while writing: with one kept, the trim submits the LRU one and moves on - the 'writing' entry
    //    is no longer counted, so the next conversation stays; both results apply when drained
    {
        Lines lines;
        ConvOpts o = opts_for(dir.string());
        o.keep_n = 1;
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({30, 31, 32, 33, 34, 35, 36, 37}, 1));
        tbl.parked.push_back(make_conv({40, 41, 42, 43, 44, 45, 46, 47}, 2));
        tbl.trim_parked();
        assert(tbl.parked.size() == 2);
        int writing_j = -1;
        for (int j = 0; j < 2; ++j)
            if (tbl.parked[j].writing) writing_j = j;
        assert(writing_j >= 0);   // (the LRU one is on its way ...)
        for (int j = 0; j < 2; ++j)
            if (j != writing_j) assert(tbl.parked[j].loaded);   // (... and the other stays kept: the trim moved on)
        assert(drained(tbl));
        assert(!tbl.parked[writing_j].loaded && fs::exists(tbl.parked[writing_j].file));
        assert(tbl.parked[writing_j == 0 ? 1 : 0].loaded);   // (the kept one: still in RAM, untouched)
        assert(lines.has("went to the folder"));
    }

    // 5. over the held cap the write is synchronous, as today: a refused submit falls through to the
    //    serve-thread write (SAGUARO_IK2_KEEP_GB is the writer's cap; here a hair over nothing)
    {
        Lines lines;
        ConvOpts o = opts_for(dir.string());
        o.keep_gb = 1e-9;   // (a 1-byte held cap: every submit is refused)
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({50, 51, 52, 53, 54, 55, 56, 57}, 1));
        tbl.trim_parked();
        assert(!tbl.parked[0].writing);   // (never on the writer's queue)
        assert(!tbl.parked[0].loaded && !tbl.parked[0].payload);
        assert(fs::exists(tbl.parked[0].file));
        assert(lines.has("went to the folder"));
        (void) lines;
    }

    // 6. the engine end: save_all submits every conversation worth it, flushes within the deadline and
    //    counts - written here, none dropped; a conversation too short to be worth saving is neither
    {
        Lines lines;
        Table tbl(opts_for(dir.string()), [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({60, 61, 62, 63, 64, 65, 66, 67}, 1));
        tbl.parked.push_back(make_conv({70, 71, 72, 73, 74, 75, 76, 77}, 2));
        const auto wd = tbl.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        assert(wd.first == 2 && wd.second == 0);
        for (const auto& cv : tbl.parked)
            assert(!cv.loaded && fs::exists(cv.file));
        ConvOpts o = tbl.opts();
        o.slot_min = 100;   // (a conversation below it is not worth saving: left as it is, counted as neither)
        Table tbl2(o, [&lines](const std::string& s) { lines(s); });
        tbl2.parked.push_back(make_conv({80, 81}, 1));
        const auto wd2 = tbl2.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        assert(wd2.first == 0 && wd2.second == 0);
        assert(tbl2.parked[0].loaded);
        (void) lines;
    }

    // 7. SAGUARO_IK2_SLOT_BG=0: synchronous as before bl12 - no 'writing' ever, the trim's write is the
    //    serve thread's
    {
        Lines lines;
        ConvOpts o = opts_for(dir.string());
        o.bg = false;
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({90, 91, 92, 93, 94, 95, 96, 97}, 1));
        tbl.trim_parked();
        assert(!tbl.parked[0].writing && !tbl.parked[0].loaded);
        assert(fs::exists(tbl.parked[0].file));
        assert(lines.has("went to the folder"));
    }

    // 8. int-134 card smoke: under a cap that holds ONE conversation, each save makes room by removing the oldest
    //    file - a write still in flight is waited out (its file then counted once, as the folder's) instead of
    //    pricing the next save at twice its size and refusing it
    {
        const fs::path d8 = dir / "cap";
        fs::create_directories(d8);
        Lines lines;
        ConvOpts o = opts_for(d8.string());
        o.keep_free = 0;
        o.slot_cap = 48 * 1024;   // (one ~33 KB file fits, two do not)
        o.stat_bytes = [](const std::string& f) {   // (the file's own size: ZFS compresses and reports blocks late)
            std::error_code ec;
            const auto n = fs::file_size(f, ec);
            return ec ? (uint64_t) 0 : (uint64_t) n;
        };
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        auto big = [](std::vector<int> h, uint64_t used) {
            Conv cv = make_conv(std::move(h), used);
            cv.payload->fk.assign(1, std::vector<uint8_t>(16384, 1));
            cv.payload->fv.assign(1, std::vector<uint8_t>(16384, 2));
            return cv;
        };
        tbl.parked.push_back(big({200, 201, 202}, 1));
        tbl.parked.push_back(big({210, 211, 212}, 2));
        tbl.parked.push_back(big({220, 221, 222}, 3));
        const auto wd = tbl.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        assert(!lines.has("not saved"));   // (no save refused: room made each time)
        assert(lines.has("size cap"));   // (the eviction says so, naming the size limit)
        assert(lines.has("GB at most"));   // (with the cap's value)
        int files = 0;
        uint64_t bytes = 0;
        for (const auto& de : fs::directory_iterator(d8))
            if (de.path().extension() == ".ik2c") ++files, bytes += (uint64_t) fs::file_size(de.path());
        assert(files == 1 && bytes <= o.slot_cap);   // (the newest stands; the older were removed to make room)
        assert(wd.first >= 1);
    }

    // 9. the same with the real measure (no seam: on ZFS the blocks arrive late - the folder counts a file's size at
    //    least, session_cap's on_disk_bytes, so the cap holds there too): under a cap that holds ONE conversation, each save makes room by removing the oldest
    //    file - a write still in flight is waited out (its file then counted once, as the folder's) instead of
    //    pricing the next save at twice its size and refusing it
    {
        const fs::path d8 = dir / "cap-real";
        fs::create_directories(d8);
        Lines lines;
        ConvOpts o = opts_for(d8.string());
        o.keep_free = 0;
        o.slot_cap = 48 * 1024;   // (one ~33 KB file fits, two do not)
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        auto big = [](std::vector<int> h, uint64_t used) {
            Conv cv = make_conv(std::move(h), used);
            cv.payload->fk.assign(1, std::vector<uint8_t>(16384, 1));
            cv.payload->fv.assign(1, std::vector<uint8_t>(16384, 2));
            return cv;
        };
        tbl.parked.push_back(big({200, 201, 202}, 1));
        tbl.parked.push_back(big({210, 211, 212}, 2));
        tbl.parked.push_back(big({220, 221, 222}, 3));
        const auto wd = tbl.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        assert(!lines.has("not saved"));   // (no save refused: room made each time)
        assert(lines.has("size cap"));   // (the eviction says so, naming the size limit)
        assert(lines.has("GB at most"));   // (with the cap's value)
        int files = 0;
        uint64_t bytes = 0;
        for (const auto& de : fs::directory_iterator(d8))
            if (de.path().extension() == ".ik2c") ++files, bytes += (uint64_t) fs::file_size(de.path());
        assert(files == 1 && bytes <= o.slot_cap);   // (the newest stands; the older were removed to make room)
        assert(wd.first >= 1);
    }

    // 9b. a write that lands between the plan and the look at its .tmp: the plan counted the .tmp as unremovable, the
    //    look finds it gone.  The size seam forces that order - the plan's measure of the .tmp returns only once the
    //    file has its final name - and the second conversation must still be saved
    {
        const fs::path d9 = dir / "cap-landed";
        fs::create_directories(d9);
        Lines lines;
        ConvOpts o = opts_for(d9.string());
        o.keep_free = 0;
        o.slot_cap = (uint64_t) 96 << 20;   // (one 64 MB file fits, two do not)
        int looks = 0, held = 0;            // (the serve thread's only)
        o.stat_bytes = [&](const std::string& f) {
            std::error_code ec;
            const auto n = fs::file_size(f, ec);
            const uint64_t size = ec ? (uint64_t) 0 : (uint64_t) n;
            if (!ec && fs::path(f).extension() == ".tmp" && ++looks == 2)   // (1: in_flight_rest; 2: the folder's use)
                held += within(20.0, [&] { return !fs::exists(f); });
            return size;
        };
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        auto big = [](std::vector<int> h, uint64_t used) {
            Conv cv = make_conv(std::move(h), used);
            cv.payload->fk.assign(1, std::vector<uint8_t>((size_t) 32 << 20, 1));
            cv.payload->fv.assign(1, std::vector<uint8_t>((size_t) 32 << 20, 2));
            return cv;
        };
        Conv second = big({310, 311, 312}, 2);   // (made before the first write starts: 64 MB take as long as the write)
        tbl.parked.push_back(big({300, 301, 302}, 1));
        tbl.trim_parked();
        const std::string first = ik2::convs::conv_path(o.dir, {300, 301, 302});
        assert(within(20.0, [&] { return fs::exists(first + ".tmp") || fs::exists(first); }));
        tbl.parked.push_back(std::move(second));
        tbl.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(30));
        std::printf("ik2_convs_test: a write landed under the plan: %s\n", held ? "yes" : "no (it was done before)");
        assert(!lines.has("not saved"));
        assert(fs::exists(ik2::convs::conv_path(o.dir, {310, 311, 312})));
    }

    // 10. kv-priority (Ken 12-07, RULE memory: context-wins-over-caches): evict_for - the RAM a growing
    //    conversation's K/V asks of the parked conversations.  The least recent payload leaves first; one
    //    whose file is whole keeps its head (the payload's bytes back, the file stands); one worth saving
    //    is written first even with the writer on (the RAM must be free when the call returns); one that
    //    cannot be kept goes as trim_parked drops it; the floor is no payload in RAM and the pool
    //    (keep_n / keep_gb) is never above itself - the call only empties it
    {
        const fs::path d10 = dir / "evict";
        fs::create_directories(d10);
        Lines lines;
        ConvOpts o = opts_for(d10.string());
        assert(o.keep_n == 0);
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        assert(tbl.evict_for(0) == 0);          // (nothing asked: nothing moves)
        assert(tbl.evict_for(1000) == 0);       // (nothing parked: nothing to give)

        // (a file-whole conversation: the payload leaves RAM, the head and the file stay)
        Conv whole = make_conv({100, 101, 102, 103, 104, 105, 106, 107}, 1);
        std::atomic<bool> none{false};
        assert(ik2::convs::write_conv_file(tbl.opts(), whole.hist, whole.sig, *whole.payload, "", none));
        whole.file = ik2::convs::conv_path(o.dir, whole.hist);
        whole.dirty = false;
        const uint64_t whole_b = whole.bytes();
        tbl.parked.push_back(whole);
        // (a dirty one, more recent: worth saving, written when the pressure reaches it)
        tbl.parked.push_back(make_conv({110, 111, 112, 113, 114, 115, 116, 117}, 2));

        const uint64_t freed_all = tbl.evict_for(1ull << 40);
        assert(freed_all >= 2 * whole_b);       // (both payloads' bytes are back - the file-whole one and the written one)
        assert(!tbl.parked[0].loaded && !tbl.parked[0].payload);
        assert(!tbl.parked[0].dirty && !tbl.parked[0].file.empty() && fs::exists(tbl.parked[0].file));
        assert(tbl.parked[0].points.size() == 2);   // (the head stands: a later request re-reads the file)
        assert(!tbl.parked[1].loaded && !tbl.parked[1].payload);
        assert(fs::exists(tbl.parked[1].file));   // (written to the folder on the way out - the writer on or off)
        assert(!tbl.parked[1].writing);           // (the write was this call's own, not the writer's queue)
        assert(lines.has("went to the folder"));
        assert(tbl.opts().keep_n == 0 && tbl.opts().keep_gb == 8.0);   // (the pool is never above itself)
        assert(tbl.evict_for(1000) == 0);       // (the floor: no payload left in RAM, nothing more to give)

        // (the least recent leaves first: one conversation's worth of bytes takes one, not two)
        Lines lines2;
        Table tbl2(o, [&lines2](const std::string& s) { lines2(s); });
        tbl2.parked.push_back(make_conv({120, 121, 122, 123, 124, 125, 126, 127}, 1));
        tbl2.parked.push_back(make_conv({130, 131, 132, 133, 134, 135, 136, 137}, 2));
        const uint64_t one = tbl2.parked[0].bytes();
        assert(tbl2.evict_for(one) == one);
        assert(!tbl2.parked[0].loaded && fs::exists(tbl2.parked[0].file));   // (the LRU one went)
        assert(tbl2.parked[1].loaded && tbl2.parked[1].payload);             // (the recent one stays kept)
        (void) lines2;

        // (one that cannot be kept goes as trim_parked drops it: below the save worth, no folder to write to)
        Lines lines3;
        ConvOpts o3 = opts_for(d10.string());
        o3.slot_min = 100;                       // (an 8-token conversation is not worth saving)
        Table tbl3(o3, [&lines3](const std::string& s) { lines3(s); });
        tbl3.parked.push_back(make_conv({140, 141, 142, 143, 144, 145, 146, 147}, 1));
        const uint64_t lost_b = tbl3.parked[0].bytes();
        assert(tbl3.evict_for(1000) == lost_b);  // (the payload's bytes are the give, counted as they leave)
        assert(tbl3.parked.empty());             // (the entry went: no payload, no file, nothing left to lose)
        assert(lines3.has("was dropped"));
        (void) lines3;
    }

    // 11. evict-skip-saved: the decision table (QFN's session_dir_test block at this engine's seam) - the
    //     folder's file for exactly these tokens and picture hashes (its head confirmed: identity, tokens,
    //     pictures) -> already_saved; longer / shorter / different tokens / different pictures / a foreign
    //     file / no folder -> not; a write of exactly it queued or running -> saved (it lands, QFN's
    //     land_turn) and, once landed, saved by the file
    {
        const fs::path d10 = dir / "skip";
        fs::create_directories(d10);
        Lines lines;
        ConvOpts o = opts_for(d10.string());
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        std::atomic<bool> none{false};
        const std::vector<int> hist = {100, 101, 102, 103, 104, 105, 106, 107};
        const Conv base = make_conv(hist, 1);
        assert(ik2::convs::write_conv_file(o, base.hist, base.sig, *base.payload, "", none));
        assert(tbl.already_saved(hist, base.sig));   // (the same identity at the same length: saved)
        assert(!tbl.already_saved({100, 101, 102, 103, 104, 105, 106, 107, 108}, base.sig));   // (it grew)
        assert(!tbl.already_saved({100, 101, 102, 103, 104}, base.sig));   // (it was rewound)
        assert(!tbl.already_saved({200, 201, 202, 203, 204, 205, 206, 207}, base.sig));   // (another one's tokens)
        std::vector<uint64_t> sig2 = base.sig;
        sig2[3] = 7;
        assert(!tbl.already_saved(hist, sig2));   // (the same tokens with another picture at 3)
        // a file of another identity in the folder never stands for its conversation: the head says so
        ConvOpts fo = o;
        fo.ident = "another|model|1|f16|1|8|16|0|v1";
        const std::vector<int> hist_f = {300, 301, 302, 303, 304, 305, 306, 307};
        assert(ik2::convs::write_conv_file(fo, hist_f, base.sig, *base.payload, "", none));
        assert(!tbl.already_saved(hist_f, base.sig));
        assert(tbl.already_saved(hist, base.sig));   // (its own file still stands for its own)
        // no folder: nothing is saved
        ConvOpts nofolder = o;
        nofolder.dir = "";
        Table tbl_nf(nofolder, [&lines](const std::string& s) { lines(s); });
        assert(!tbl_nf.on() && !tbl_nf.already_saved(hist, base.sig));
        // a write of exactly it queued or running: the skip stands and the write lands
        Table tbl2(o, [&lines](const std::string& s) { lines(s); });
        const std::vector<int> hist2 = {400, 401, 402, 403, 404, 405, 406, 407};
        tbl2.parked.push_back(make_conv(hist2, 1));
        tbl2.trim_parked();   // (submitted: queued or running now)
        assert(tbl2.already_saved(hist2, tbl2.parked[0].sig));
        assert(drained(tbl2));
        assert(tbl2.already_saved(hist2, tbl2.parked[0].sig));   // (landed: the file is it)
        (void) lines;
    }

    // 12. evict-skip-saved, observable: a conversation the folder already holds is not rewritten - the
    //     trim, save_now and save_all all skip it (the file keeps the bytes it has), and the entry stands
    //     as saved; a conversation that grew IS written (a new name's file, the older one standing)
    {
        const fs::path d11 = dir / "skip-write";
        fs::create_directories(d11);
        Lines lines;
        ConvOpts o = opts_for(d11.string());
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        std::atomic<bool> none{false};
        const std::vector<int> hist = {500, 501, 502, 503, 504, 505, 506, 507};
        const Conv first = make_conv(hist, 1);
        assert(ik2::convs::write_conv_file(o, hist, first.sig, *first.payload, "", none));
        const std::string path = ik2::convs::conv_path(o.dir, hist);
        auto marker = [](uint8_t b) { return std::vector<uint8_t>(8, b); };
        auto file_fk0 = [&] {
            Conv back;
            assert(ik2::convs::read_conv(o, path, back, false));
            return back.payload->fk[0];
        };
        assert(file_fk0() == marker(1));
        // the re-park of the unchanged conversation: a fresh dirty Conv whose payload's bytes this engine
        // would never write for it - a write would show; the skip must not
        Conv again = make_conv(hist, 2);
        again.payload->fk.assign(1, marker(9));
        tbl.parked.push_back(again);
        tbl.trim_parked();
        assert(lines.has("already saved at its length: no write"));
        assert(!tbl.parked.empty() && !tbl.parked[0].loaded && !tbl.parked[0].dirty);
        assert(tbl.parked[0].file == path);
        assert(file_fk0() == marker(1));   // (the file's bytes never changed)
        // save_now on it: no room made, no rewrite - true, the head joins as any saved one's
        Conv again2 = make_conv(hist, 3);
        again2.payload->fk.assign(1, marker(9));
        assert(tbl.save_now(again2));
        assert(file_fk0() == marker(1));
        // save_all on it: nothing written, nothing dropped (it stands as saved)
        Lines lines2;
        Table tbl2(o, [&lines2](const std::string& s) { lines2(s); });
        Conv un = make_conv(hist, 5);
        un.payload->fk.assign(1, marker(9));
        tbl2.parked.push_back(un);
        const auto wd = tbl2.save_all(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        assert(wd.first == 0 && wd.second == 0);
        assert(!tbl2.parked[0].dirty);
        assert(file_fk0() == marker(1));
        // the conversation grew: a new name's file is written, the older one stands (save_now removes none)
        Conv grown = make_conv({500, 501, 502, 503, 504, 505, 506, 507, 508}, 4);
        assert(tbl.save_now(grown));
        assert(fs::exists(ik2::convs::conv_path(o.dir, grown.hist)));
        assert(fs::exists(path));
        (void) lines2;
    }

    // 13. the write-behind delay (SAGUARO_TURN_SAVE_DELAY_S through ConvOpts::delay_s): a submitted write
    //     waits out the delay - a conversation taken back inside it is claimed, the queued write dropped and
    //     the payload serves (the drop-on-go-on of the delay) - and the exit writes what is queued regardless
    //     (BgWriter's destructor flushes past the delay)
    {
        Lines lines;
        ConvOpts o = opts_for(dir.string());
        o.delay_s = 60.0;   // (a minute: the scenario is measured in ms)
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        tbl.parked.push_back(make_conv({150, 151, 152, 153, 154, 155, 156, 157}, 1));
        tbl.trim_parked();
        assert(tbl.parked.size() == 1 && tbl.parked[0].writing);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        tbl.drain();
        assert(tbl.parked[0].writing);   // (still queued under the delay: the write has not run)
        const std::string path = ik2::convs::conv_path(o.dir, tbl.parked[0].hist);
        assert(!fs::exists(path) && !fs::exists(path + ".tmp"));
        assert(!tbl.claim_writing(tbl.parked[0]));   // (taken back: the queued write is dropped, not run)
        assert(!tbl.parked[0].writing && tbl.parked[0].loaded && tbl.parked[0].payload);
        assert(!fs::exists(path));
        assert(drained(tbl));   // (the drain has nothing to apply: the claimed write reports nothing)
        // (the exit writes what is queued regardless of the delay: tbl2's destruction flushes its writer)
        const std::string path2 = ik2::convs::conv_path(o.dir, {160, 161, 162, 163, 164, 165, 166, 167});
        {
            Table tbl2(o, [&lines](const std::string& s) { lines(s); });
            tbl2.parked.push_back(make_conv({160, 161, 162, 163, 164, 165, 166, 167}, 1));
            tbl2.trim_parked();
            assert(tbl2.parked[0].writing);
            assert(!fs::exists(path2));
        }
        assert(fs::exists(path2));
    }

    // 11. the age limit at the start scan: an 8-day-old file goes, named with the limit and its age
    {
        const fs::path d11 = dir / "age";
        fs::create_directories(d11);
        ConvOpts o = opts_for(d11.string());
        o.days = 7.0;
        Conv cv = make_conv({300, 301, 302}, 1);
        std::atomic<bool> none{false};
        assert(ik2::convs::write_conv_file(o, cv.hist, cv.sig, *cv.payload, "", none));
        const std::string path = ik2::convs::conv_path(o.dir, cv.hist);
        assert(fs::exists(path));
        std::error_code ec;
        fs::last_write_time(path, fs::file_time_type::clock::now() - std::chrono::hours(24 * 8), ec);
        assert(!ec);
        Lines lines;
        Table tbl(o, [&lines](const std::string& s) { lines(s); });
        tbl.load_folder();
        assert(!fs::exists(path) && tbl.parked.empty());
        assert(lines.has("older than the age limit") && lines.has("7.0 days at most") && lines.has("days since last use"));
    }

    fs::remove_all(dir);
    std::printf("ik2_convs_test: ok\n");
    return 0;
}