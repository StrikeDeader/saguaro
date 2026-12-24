// tests/ds4_slots_test.cpp - bl11: maya-ds4 --serve's conversation slot table and its state rules
// (src/ds4/ds4_slots.hpp) against a real BgWriter (include/saguaro/program/bg_writer.hpp): ram -> writing -> disk,
// take while writing (claim stops the write, the RAM copy stays), drop while writing, claim after the write
// finished (the file is complete, the slot commits), a failed write's slot drops, and the cap loop's pick
// (lru_ram) skips a writing slot so it is never resubmitted.  Pure C++, no CUDA, no model: fake write fns and
// 1 ms sleeps, total under 2 s (as tests/bg_writer_test.cpp).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "saguaro/program/bg_writer.hpp"

#include "../src/ds4/ds4_slots.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using maya::ds4::SlotRec;
using maya::ds4::SlotState;
using maya::ds4::SlotTable;
using maya::program::BgWriter;
using State = BgWriter::State;
namespace fs = std::filesystem;

namespace {

// Poll `f` once a millisecond until it is true or `limit` seconds pass: the writer thread's beats, never a fixed
// sleep that would flake on a loaded machine (as tests/bg_writer_test.cpp's).
template <class F>
bool within(double limit_s, F f) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!f()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > limit_s) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

std::shared_ptr<std::vector<uint8_t>> bytes_of(const char* s) {
    return std::make_shared<std::vector<uint8_t>>(s, s + std::strlen(s));
}

// One kept conversation's row: the table's bookkeeping never looks at the bytes' content, only their size
SlotRec make_slot(uint64_t used, const char* data) {
    SlotRec s;
    s.tokens = {1, 2, 3};
    s.used = used;
    s.data = bytes_of(data);
    s.cks = {2};
    s.pics.push_back({7, 99});
    return s;
}

// A write fn like the engine's slot_write_job: the bytes go in blocks, so a cancelled write stops at its next
// block and removes its .tmp; the file is renamed into place only when it is complete
std::function<bool(const std::atomic<bool>&)> file_writer(std::string path,
                                                          std::shared_ptr<std::vector<uint8_t>> data) {
    return [path, data](const std::atomic<bool>& cancel) -> bool {
        std::ofstream f(path + ".tmp", std::ios::binary | std::ios::trunc);
        size_t off = 0;
        const size_t block = 2;
        while (off < data->size()) {
            if (cancel.load(std::memory_order_relaxed)) {
                f.close();
                std::filesystem::remove(path + ".tmp");
                return false;
            }
            const size_t k = std::min(block, data->size() - off);
            f.write((const char*) data->data() + off, (std::streamsize) k);
            off += k;
        }
        f.flush();
        if (!f) {
            std::filesystem::remove(path + ".tmp");
            return false;
        }
        std::error_code ec;
        fs::rename(path + ".tmp", path, ec);
        return !ec;
    };
}

// A write fn that reports it started, then spins until cancelled (a write in flight when the take or the drop
// claims its key)
std::function<bool(const std::atomic<bool>&)> spinner(std::shared_ptr<std::atomic<bool>> started) {
    return [started](const std::atomic<bool>& cancel) -> bool {
        started->store(true);
        for (int i = 0; i < 100000 && !cancel.load(std::memory_order_relaxed); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return false;
    };
}

BgWriter make_writer() {
    BgWriter::Options o;
    o.delay_s = 0;   // (the engine's: DS4 only writes the slot that leaves RAM, so no delay is needed)
    return BgWriter(std::move(o));
}

}  // namespace

int main() {
    std::random_device rd;
    const fs::path dir =
        fs::temp_directory_path() / ("ds4_slots_test-" + std::to_string(rd()) + "-" +
                                     std::to_string((long) std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{dir};

    // ram -> writing -> disk: the cap loop's pick, the submit's mark, the drained Result's commit
    {
        SlotTable t;
        const size_t i = t.add(make_slot(1, "hello"));
        int ram = 0, disk = 0;
        t.count(ram, disk);
        assert(ram == 1 && disk == 0);
        assert(t.ram_bytes() == 5);
        assert(t.lru_ram() == i);
        BgWriter w = make_writer();
        const std::string path = (dir / "a.bin").string();
        const auto data = t.slots()[i].data;
        BgWriter::Job j;
        j.key = 7;
        j.bytes = data->size();
        j.write = file_writer(path, data);
        assert(w.submit(j));
        t.mark_writing(i, 7, path);
        assert(t.slots()[i].state == SlotState::writing);
        assert(t.find_writing(7) == i);
        assert(t.lru_ram() == SIZE_MAX);   // (the cap loop skips it: not resubmitted)
        assert(within(5.0, [&] { return w.state(7) == State::yes; }));
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.size() == 1 && res[0].key == 7 && res[0].ok);
        const size_t k = t.find_writing(res[0].key);
        assert(k == i);
        t.to_disk(k, path);
        assert(t.slots()[i].state == SlotState::disk);
        assert(t.slots()[i].data == nullptr);   // (the RAM copy goes with the commit)
        assert(t.slots()[i].path == path);
        assert(t.slots()[i].bytes == 5);
        assert(t.slots()[i].wkey == 0 && t.slots()[i].wpath.empty());
        t.count(ram, disk);
        assert(ram == 0 && disk == 1);
        assert(t.ram_bytes() == 0);
        std::ifstream f(path, std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        assert(s == "hello");
    }

    // the cap loop's pick: the least recently used RAM slot, a writing one skipped even when it is the older LRU
    {
        SlotTable t;
        const size_t a = t.add(make_slot(1, "aaa"));   // (the older one)
        const size_t b = t.add(make_slot(2, "bbb"));
        assert(t.lru_ram() == a);
        t.mark_writing(a, 11, (dir / "w.bin").string());
        assert(t.lru_ram() == b);
        int ram = 0, disk = 0;
        t.count(ram, disk);
        assert(ram == 2);           // (a writing slot's copy still counts as RAM until its result is drained)
        assert(t.ram_bytes() == 6);
        t.to_disk(a, (dir / "w.bin").string());
        assert(t.lru_ram() == b);   // (a is a disk slot now: only b is RAM)
        t.mark_writing(b, 12, (dir / "w2.bin").string());
        assert(t.lru_ram() == SIZE_MAX);
    }

    // take while writing: claim stops the running write (it reports nothing - the caller knows from claim's
    // return), the slot falls back to ram with its copy still held
    {
        SlotTable t;
        const size_t i = t.add(make_slot(1, "ccc"));
        BgWriter w = make_writer();
        const auto started = std::make_shared<std::atomic<bool>>(false);
        BgWriter::Job j;
        j.key = 21;
        j.bytes = 3;
        j.write = spinner(started);
        assert(w.submit(j));
        t.mark_writing(i, 21, (dir / "spin.bin").string());
        assert(within(5.0, [&] { return started->load(); }));
        assert(!w.claim(21));
        assert(w.state(21) == State::no);
        t.to_ram(i);
        assert(t.slots()[i].state == SlotState::ram);
        assert(t.slots()[i].data != nullptr && t.slots()[i].data->size() == 3);
        assert(t.slots()[i].wkey == 0 && t.slots()[i].wpath.empty());
        assert(t.lru_ram() == i);   // (it is RAM again: the cap loop may pick it)
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.empty());   // (a cancelled write reports nothing: no done, no Result)
    }

    // the take arrives after the write finished: claim returns true (the file is complete) and the slot commits
    {
        SlotTable t;
        const size_t i = t.add(make_slot(1, "ddd"));
        BgWriter w = make_writer();
        const std::string path = (dir / "d.bin").string();
        const auto data = t.slots()[i].data;
        BgWriter::Job j;
        j.key = 31;
        j.bytes = data->size();
        j.write = file_writer(path, data);
        assert(w.submit(j));
        t.mark_writing(i, 31, path);
        assert(within(5.0, [&] { return w.state(31) == State::yes; }));
        assert(w.claim(31));
        t.to_disk(i, t.slots()[i].wpath);
        assert(t.slots()[i].state == SlotState::disk);
        assert(t.slots()[i].path == path);
        assert(t.slots()[i].data == nullptr);
        assert(fs::exists(path));
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.empty());   // (claim took the key's queued Result with it: no second report)
    }

    // drop while writing (superseded, trimmed): claim first - the dropped conversation is never written
    {
        SlotTable t;
        const size_t i = t.add(make_slot(1, "eee"));
        BgWriter w = make_writer();
        const auto started = std::make_shared<std::atomic<bool>>(false);
        BgWriter::Job j;
        j.key = 41;
        j.bytes = 3;
        j.write = spinner(started);
        assert(w.submit(j));
        t.mark_writing(i, 41, (dir / "spin2.bin").string());
        assert(within(5.0, [&] { return started->load(); }));
        assert(!w.claim(41));
        t.drop(i);
        assert(t.empty());
        assert(t.find_writing(41) == SIZE_MAX);
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.empty());
    }

    // a failed write (the free-space guard's refusal, a failed write): its Result says so and the slot drops
    {
        SlotTable t;
        const size_t i = t.add(make_slot(1, "fff"));
        BgWriter w = make_writer();
        BgWriter::Job j;
        j.key = 51;
        j.bytes = 3;
        j.write = [](const std::atomic<bool>&) -> bool { return false; };
        assert(w.submit(j));
        t.mark_writing(i, 51, (dir / "fail.bin").string());
        assert(within(5.0, [&] { return w.state(51) == State::no; }));
        std::vector<BgWriter::Result> res;
        w.drain_done(res);
        assert(res.size() == 1 && res[0].key == 51 && !res[0].ok);
        const size_t k = t.find_writing(res[0].key);
        assert(k == i);
        t.drop(k);   // (the engine's slot_drop: the bytes die with the slot, as today's false did)
        assert(t.empty());
    }

    // a slot read back from the folder at startup: disk from the start (add keeps the state it is given)
    {
        SlotTable t;
        SlotRec s = make_slot(1, "ggg");
        s.path = (dir / "g.bin").string();
        s.data.reset();
        s.state = SlotState::disk;
        t.add(std::move(s));
        int ram = 0, disk = 0;
        t.count(ram, disk);
        assert(ram == 0 && disk == 1);
        assert(t.lru_ram() == SIZE_MAX);
        assert(t.ram_bytes() == 0);
    }

    // int-134 review: the room plan before a write drops disk slots - one BELOW the slot being written moves it
    // down a row, so the engine re-finds it by its stamp (index_of) instead of keeping the index; and the bytes of
    // the writes in flight count toward the room (writing_bytes)
    {
        SlotTable t;
        SlotRec d = make_slot(1, "old disk one");
        d.path = (dir / "d.bin").string();
        d.data.reset();
        d.state = SlotState::disk;
        t.add(std::move(d));                                  // row 0: the folder's LRU, the room plan's victim
        t.add(make_slot(2, "writing"));                       // row 1
        t.mark_writing(1, 77, (dir / "w.bin").string());
        size_t i = t.add(make_slot(3, "the one to write"));   // row 2: the cap loop's pick
        assert(t.writing_bytes() == std::string("writing").size());
        const uint64_t stamp = t.slots()[i].used;
        t.drop(0);                                            // (slot_room dropped the disk slot below it)
        assert(t.slots()[i - 1].used == stamp && (i >= t.size() || t.slots()[i].used != stamp));
        i = t.index_of(stamp);
        assert(i == 1 && t.slots()[i].data && t.slots()[i].used == 3);   // re-found: its data, not a null deref
        assert(t.index_of(1) == SIZE_MAX);                    // the dropped one is gone
    }

    std::printf("ds4_slots_test: OK\n");
    return 0;
}