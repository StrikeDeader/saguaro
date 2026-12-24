// runtime/conv/include/saguaro/conv/store.hpp - conv::Store: the conversations a model host holds, their state
// parts, and their tiers (ref/ARCH-saguaro.md 3, 5.5 and 10; SPEC LIFE-I5, LIFE-I6; D-003).
//
// A conversation owns its state (ARCH 5.5: "conversation-owned K/V, rows as views"): the Store allocates every
// StatePart the model's ModelSpec declared, hands the regions to the model as a KvView per call, and moves them
// as bytes - the model never writes sessions (ARCH 3). The tiers, newest first:
//   device  the regions are allocated (VRAM for the vram parts, host memory for the host parts);
//   host    parked: every part's bytes in host memory, the device regions given back;
//   file    saved under the session dir (the header + the parts' bytes), nothing in memory.
//
// The identity is QFN's continuation rule (engines/qfn/include/saguaro_qfn/program/conv_identity.hpp:99-145,
// Table::find - a request continues a conversation iff its prompt starts with exactly that conversation's
// history; the longest match wins, a tie goes to the request's hint, then the newest; the hint is never the
// match), over two histories per record, since the host keeps no per-position state of its own:
//   fed     every token the state holds, in position order (the prompt, then each decoded token the model fed);
//           a prompt that starts with all of it continues at pos = fed.size();
//   ckpt    the reply-start checkpoint: the fixed parts' bytes at one point of the last read - before the prompt's
//           last turn start (HostConfig::turn_token), as QFN's held_prefix (conv_identity.hpp:189-202): a next
//           turn re-renders the history up to there but not the reply's header or the reply, so it still reuses
//           all of it (thinking templates that add or strip <think>); with no turn token, one token before the
//           prompt's end, so a regenerate (the same prompt again) reuses all but its last token. A per-cell part
//           needs no checkpoint: the cells below the checkpoint are not rewritten by the reads and steps past it
//           (model.hpp's SeqView contract; a family's own slot at pos - 1 is rewritten from its token each call).
//           QFN's edited_prefix (an edit deep in the history going on from the slot's own state) is NOT ported:
//           a recurrent state cannot roll back to an arbitrary position, so such an edit reads from 0.
// Anything else reads from position 0 (the model's "pos 0 starts over").
//
// THE LAYOUT RULE the Store relies on (model.hpp's PartView): a per-cell region is position-major - position p's
// bytes_per_cell bytes at (p - region start) * bytes_per_cell - so the Store grows a region and parks it by its
// [0, used) prefix (run by run for a part of several runs, StatePart::blocks). A fixed part is moved whole.
//
// THE WINDOW (StoreConfig::window_cells; QFN's KV streaming - --kv-resident's newest cells on the card, the
// rest on the host, engines/qfn/src/program/generate.cpp plan_demand + include/saguaro_qfn/core/kv_host_growth.hpp):
// a per-cell Tier::both part keeps at most window_cells positions in its VRAM region; past them the oldest
// cells move to its host region ([0, split)), which grows in host_step_cells steps by doubling - context not
// in use costs nothing. The slide keeps [need - window / 2, need) on the card (the family's PartArena::ensure
// rule, models/nemochonk/model/nc_state.cpp). The other per-cell parts (VRAM-only) grow to the context.
//
// One owner: the sched thread (ARCH 2.1). No locks.
#pragma once

#include "saguaro/mem/part_memory.hpp"
#include "saguaro/model/model.hpp"

#include <chrono>
#include <cstdint>
#include <span>
#include <functional>
#include <ostream>
#include <string>
#include <vector>

namespace saguaro::conv {

enum class Tier : uint8_t { device, host, file };
const char* tier_name(Tier t);

struct StoreConfig {
    int64_t initial_cells = 4096;  // a new conversation's per-cell capacity (grown by doubling, ARCH 5.6's elastic)
    int64_t max_cells = 0;         // the context: no part grows past it (0: initial_cells)
    int resident = 4;              // conversations kept on the device tier; an idle one past it parks (LRU)
    int keep = 64;                 // conversations kept at all (conv_identity.hpp's kMaxRecords); past it the
                                   // LRU idle one is saved (with a session dir) or dropped
    std::string dir;               // the session dir (empty: no files)
    std::string identity;          // the model's identity (family + pack + state layout): a file of another drops
    std::vector<int> part_dev;     // each part's device (the plan's; -1 for a host part)
    // The VRAM window of the per-cell Tier::both parts (QFN's --kv-resident: the newest cells on the card, the
    // older ones in a host region that grows with the conversation - kv_host_growth.hpp's start + doubling).
    // 0 (or >= max_cells): every cell in VRAM. A call's span (a read chunk + the draft width) must stay within
    // window / 2: a slide keeps [need - window / 2, need) on the card.
    int64_t window_cells = 0;
    int64_t host_step_cells = 32768;   // the host region's first size and its growth unit (kv_host_growth's step)
    // Book as used (the host's give-way, model::Model::give_way): called before every card allocation of `bytes`
    // on `dev` (failed false), and once more when one fails, before its retry (failed true) - the host makes the
    // room (the family's expert cache gives way). Empty: none.
    std::function<void(int dev, size_t bytes, bool failed)> make_room;
    // The host's state budget per card (F5): how far `bytes` more on `dev` would run past what the plan left the
    // conversations there (0: within it). Past it the idle device conversations park first (least recent first),
    // then make_room. Empty: no budget (only a refused allocation parks).
    std::function<uint64_t(int dev, size_t bytes)> shortfall;
    // The host RAM the conversations held in memory may take (F8: parked bytes + host tiers); past it the LRU idle
    // one goes to its file or leaves, as past `keep`. 0: no bound.
    uint64_t keep_bytes = 0;
};

struct Record {
    uint64_t id = 0;
    int64_t hint = 0;                // the server's conversation id (a display key only, LIFE-I5)
    std::vector<int32_t> fed;        // the tokens the state holds, position order
    std::vector<int32_t> ckpt_tokens;   // the reply-start checkpoint's prompt (empty: none)
    std::vector<std::vector<uint8_t>> ckpt_fixed;   // its fixed parts' bytes (spec order; empty for per-cell)
    Tier tier = Tier::device;
    bool busy = false;               // a row holds it
    uint64_t stamp = 0;              // the last use (LRU)
    int64_t cells = 0;               // the per-cell regions' capacity (device tier)
    std::vector<model::PartView> views;            // device tier
    std::vector<std::vector<uint8_t>> parked;      // host tier: each part's bytes (a kept part's: its cells past split)
    // host tier (F8): a windowed part's host region kept through the park - already in RAM, never copied; its
    // split. Empty / base null: none
    std::vector<model::PartRegion> kept;
    std::vector<int64_t> kept_split;
    std::string file;                // file tier (and the last save's path)
    bool dirty = false;              // the state changed since `file` was written (a save writes it anew)
    std::chrono::steady_clock::time_point idle_at{};   // its last turn's end (the turn save's clock)
};

struct Match {
    Record* rec = nullptr;    // null: a new conversation
    int64_t reuse = 0;        // the positions the state serves
    bool from_ckpt = false;   // the reuse is the reply-start checkpoint's
    const char* mode = "new"; // conv_identity's Mode names: new / continue
};

struct StoreStats {
    uint64_t parks = 0, restores = 0, saves = 0, loads = 0, drops = 0, grows = 0, unslides = 0;
    uint64_t short_parks = 0;   // idle conversations parked because a card refused an allocation (dev_alloc)
    uint64_t park_bytes = 0, restore_bytes = 0;
    double park_ms = 0, restore_ms = 0;
};

class Store {
public:
    Store(const model::ModelSpec& spec, mem::PartMemory& memory, StoreConfig cfg);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // The record an admission continues (idle records only), or none. Pure: nothing moves.
    Match match(std::span<const int32_t> prompt, int64_t hint) const;
    // A new conversation on the device tier at the initial capacity; null with `err` when the memory is not there.
    Record* create(int64_t hint, std::string& err);
    // Back onto the device tier (from host or file). False with `err`: a file that does not read is dropped; a
    // memory shortage leaves the record on its tier.
    bool make_resident(Record& r, std::string& err);
    // Every per-cell part able to hold positions [0, need). False when need > max_cells or the memory is short.
    bool ensure_cells(Record& r, int64_t need, std::string& err);
    // The reply-start checkpoint: the fixed parts' bytes now, at pos = prompt.size() (the read's tokens so far).
    bool checkpoint(Record& r, std::span<const int32_t> prompt, std::string& err);
    // Roll the fixed parts back to the checkpoint (the caller then reads from ckpt_tokens.size()).
    bool restore_checkpoint(Record& r, std::string& err);
    // The next write at `pos` (a reuse that rolled back: a checkpoint restore, a shorter match): every windowed
    // part that slid past it brings [max(0, pos - window / 2), pos) back onto the card from its host tier, so
    // the write lands in VRAM again (QFN keeps the host copy authoritative and re-stages a page that left the
    // resident window as a miss: engines/qfn/src/kernels/cuda/kv_stream.cu's resolve). In place: the window's
    // cells at or past `pos` are stale anyway.
    bool unslide(Record& r, int64_t pos, std::string& err);
    // The record starts over at position 0 (G4: a read anew after a failed checkpoint restore or unslide): no
    // tokens, no checkpoint, every windowed part's window back over cell 0 (nothing to copy back: no cell is kept).
    void restart(Record& r);
    bool park(Record& r, std::string& err);   // device -> host
    // -> file (the record stays on its tier); a record whose file is current (not dirty) is not written again
    bool save(Record& r, std::string& err);
    void drop(Record& r);
    // After a turn: the LRU idle records past `resident` park, past `keep` are saved (with a dir) or dropped.
    void settle();
    // At exit: every record saved (with a dir). At start: the dir's files indexed as file-tier records.
    void save_all();
    int load_dir();

    model::KvView kv(const Record& r) const { return model::KvView{std::span<const model::PartView>(r.views)}; }
    std::vector<Record*> records();
    const StoreStats& stats() const { return stats_; }
    uint64_t device_bytes(const Record& r) const;   // its regions' bytes (device tier)
    uint64_t card_bytes(int dev) const;   // every device-tier record's per-cell regions on card `dev` (the fixed
                                          // parts are the plan's must: one set a row, not grown)
    const model::ModelSpec& spec() const { return spec_; }
    const StoreConfig& config() const { return cfg_; }
    void touch(Record& r) { r.stamp = ++tick_; }

private:
    bool alloc_views(Record& r, int64_t cells, std::string& err);
    void* dev_alloc(int dev, size_t bytes, const Record* self);
    Record* lru_idle_device(const Record* self) const;
    bool park_for_room(const Record* self);
    bool windowed(size_t i) const;
    bool host_reserve(Record& r, size_t i, int64_t cells, std::string& err);
    bool slide(Record& r, int64_t need, std::string& err);
    void recount(Record& r);
    void free_views(Record& r);
    std::vector<std::vector<uint8_t>> bytes_of(const Record& r, std::string& err) const;
    // part i's cells [from, used) (or its fixed bytes) into `out`, run-major
    bool part_to_host(const Record& r, size_t i, int64_t from, std::vector<uint8_t>& out, std::string& err) const;
    // the parts in the file format, streamed run by run from the regions (and a parked record's kept host tiers)
    bool write_parts(std::ostream& o, const Record& r, std::string& err) const;
    uint64_t host_held(const Record& r) const;   // its bytes in host RAM (parked, kept, its views' host tiers)
    void release_kept(Record& r);
    bool fill_views(Record& r, const std::vector<std::vector<uint8_t>>& bytes, std::string& err);
    size_t part_bytes(size_t i, int64_t used) const;
    bool read_file(const std::string& path, Record& r, bool header_only, std::vector<std::vector<uint8_t>>* bytes,
                   std::string& err) const;
    void forget(Record& r);

    model::ModelSpec spec_;
    mem::PartMemory& mem_;
    StoreConfig cfg_;
    std::vector<Record*> recs_;
    uint64_t next_id_ = 1, tick_ = 0;
    StoreStats stats_;
};

// The identity a session file carries: the family, the pack's name and content sample (each file's size, first
// and last MiB - QFN's session fingerprint), every part's name and shape.
std::string spec_identity(const model::ModelSpec& spec, const std::string& pack);

}  // namespace saguaro::conv
