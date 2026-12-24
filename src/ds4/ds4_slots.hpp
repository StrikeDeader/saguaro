// src/ds4/ds4_slots.hpp - maya-ds4 --serve's conversation slot table and its state rules (bl11: the background
// saves).  The table was ds4_main.cpp's `struct Slot` + the serve thread's lambdas; bl11 moves the folder write off
// the serve thread (include/saguaro/program/bg_writer.hpp, one BgWriter per engine), so the three states a slot goes
// through and the rules around them are lifted here - pure bookkeeping, no I/O, no locks, no CUDA - and their unit
// test runs on a CPU (tests/ds4_slots_test.cpp).
//
// The states (a slot's folder write in flight is the new one):
//   * ram     - the conversation's bytes are in `data` (a shared_ptr<std::vector<uint8_t>>), the state is not on
//               disk; this is what a slot_put just set aside, and what a taken-back writing slot falls back to.
//   * writing - a folder write is in flight on the BgWriter: `wkey` is its key, `wpath` the file it writes, and the
//               RAM copy is STILL held (the RAM count and the folder's byte budget count it until the write's
//               result is drained - the writer holds the bytes, bg_writer.hpp's held_bytes, the same rule).  The
//               cap loop never picks one: a slot whose write is in flight is not resubmitted.
//   * disk    - the conversation's file is in the folder (`path`, its .meta beside it), `data` released.
//
// The transitions, all on the serve thread (the writer thread never touches the table - the write job carries the
// meta fields copied by value and the data shared_ptr, ds4_main.cpp's slot_write_job):
//   * submit:  mark_writing(i, key, path) - ram -> writing; the cap loop (lru_ram) picks the slot, the engine
//              submits the job and marks it.
//   * finish:  a drained Result's slot goes to_disk(i, path) when the write finished ok (its RAM copy goes with
//              the commit), or is dropped when the write failed - done(false), as the synchronous write's false
//              was (find_writing names the slot; a slot taken back or dropped in between has no key to find).
//   * take:    a writing slot is taken back from its RAM copy; the engine claims its key first (bg_writer.hpp's
//              claim: a queued write is dropped, a running one stops at its next block).  claim returns whether
//              the file was already complete - then the slot commits (to_disk); a stopped or failed one is
//              to_ram, its copy still held.
//   * drop:    a writing slot's key is claimed first (a dropped conversation is never written); drop erases the
//              row - the engine's slot_drop removes the files of a disk slot and publishes the RAM change.
// The engine keeps what is not bookkeeping: the file writes and the .meta (meta_write / meta_read), the folder's
// byte cap (slot_trim), the model's state (slot_save / slot_load), the notes and the VRAM lines.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

// Where a slot's state stands (ram / writing / disk - see the header's note)
enum class SlotState { ram, writing, disk };

// A slot's pictures as the .meta keeps them (where a span starts, the fingerprint of its pixels): the match is
// judged from these, before the .bin is read.  A prompt's Pic carries width, height, its span's length and its
// rows too - the slot never needs them (ds4_main.cpp's pics_match compares start and hash alone)
struct SlotPic {
    int64_t start = 0;
    uint64_t hash = 0;
};

// One kept conversation: its tokens, the positions short of its end it can be taken back at, the pictures it
// holds, and its state's bytes - in RAM (`data`) or in the folder (`path`).  `used` is the slot clock's stamp of
// its last use (the LRU the cap loop writes first); `wkey` / `wpath` belong to the writing state alone
struct SlotRec {
    std::vector<int32_t> tokens;
    std::string path;                            // empty while the state is in data (RAM)
    uint64_t bytes = 0, used = 0;
    std::shared_ptr<std::vector<uint8_t>> data;   // the RAM copy (null once the file is the only copy)
    std::vector<int64_t> cks;
    std::vector<SlotPic> pics;
    uint64_t wkey = 0;                           // the BgWriter's key while writing (0: no write in flight)
    std::string wpath;                           // the file the in-flight write writes (set with wkey)
    SlotState state = SlotState::ram;
};

// The serve thread's table of the kept conversations.  No I/O and no locks live here: the engine's file writes,
// the folder's cap and the model calls stay in ds4_main.cpp, and every method runs on the serve thread alone
class SlotTable {
public:
    std::vector<SlotRec>& slots() { return slots_; }
    const std::vector<SlotRec>& slots() const { return slots_; }
    bool empty() const { return slots_.empty(); }
    size_t size() const { return slots_.size(); }

    // The RAM the table holds: a writing slot's copy still counts (the writer holds it until its result is
    // drained), so this is what the RAM byte budget (SAGUARO_DS4_SLOT_RAM_GB) and the VRAM lines count
    uint64_t ram_bytes() const {
        uint64_t total = 0;
        for (const SlotRec& s : slots_)
            if (s.data) total += s.data->size();
        return total;
    }
    // How many are in RAM (data held: ram or writing) and in the folder (disk) - the NOTE lines' counts
    void count(int& ram, int& disk) const {
        ram = disk = 0;
        for (const SlotRec& s : slots_) (s.data ? ram : disk) += 1;
    }

    // Append a slot (its state as given: ram for a slot_put's new one, disk for one read back from the folder at
    // startup); the index it took
    size_t add(SlotRec s) {
        slots_.push_back(std::move(s));
        return slots_.size() - 1;
    }

    // The slot the cap loop writes next: the least recently used one whose bytes are in RAM and whose state is
    // not already writing (a write in flight is not resubmitted); SIZE_MAX: none
    size_t lru_ram() const {
        size_t lru = SIZE_MAX;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].data && slots_[i].state == SlotState::ram &&
                (lru == SIZE_MAX || slots_[i].used < slots_[lru].used))
                lru = i;
        return lru;
    }
    // The slot a drained Result's key names (SIZE_MAX: its slot was taken back or dropped - claim forgot the key)
    size_t find_writing(uint64_t key) const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].state == SlotState::writing && slots_[i].wkey == key) return i;
        return SIZE_MAX;
    }

    // ram -> writing: the engine submitted the slot's folder write under `key` (the file it writes is `path`)
    void mark_writing(size_t i, uint64_t key, const std::string& path) {
        SlotRec& s = slots_[i];
        s.state = SlotState::writing;
        s.wkey = key;
        s.wpath = path;
    }
    // writing -> disk: the write's file is on disk at `path` (its bytes are the RAM copy's); the copy goes with
    // the commit - from here the file is the only copy
    void to_disk(size_t i, const std::string& path) {
        SlotRec& s = slots_[i];
        s.path = path;
        if (s.data) s.bytes = s.data->size();
        s.data.reset();
        s.wkey = 0;
        s.wpath.clear();
        s.state = SlotState::disk;
    }
    // writing -> ram: its write was claimed back (or never ran) - the RAM copy is still held and stays the copy
    void to_ram(size_t i) {
        SlotRec& s = slots_[i];
        s.wkey = 0;
        s.wpath.clear();
        s.state = SlotState::ram;
    }
    // erase a row (the caller claims a writing slot's key first and removes a disk slot's files).  The rows
    // after it move down one: an index held across a drop names another slot - re-find it (index_of)
    void drop(size_t i) { slots_.erase(slots_.begin() + (long) i); }
    // The row whose slot-clock stamp is `used` (unique: every add and take stamps a fresh one); SIZE_MAX: gone.
    // What a caller holding an index across something that may drop rows (the folder's room plan) re-finds it by
    size_t index_of(uint64_t used) const {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].used == used) return i;
        return SIZE_MAX;
    }
    // The RAM copies of the slots whose folder write is in flight: bytes the folder will take that are not on
    // disk yet (the room plan for the next write counts them)
    uint64_t writing_bytes() const {
        uint64_t total = 0;
        for (const SlotRec& s : slots_)
            if (s.state == SlotState::writing && s.data) total += s.data->size();
        return total;
    }

private:
    std::vector<SlotRec> slots_;
};

}  // namespace maya::ds4