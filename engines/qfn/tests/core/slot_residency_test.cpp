// engines/qfn/tests/core/slot_residency_test.cpp - opus-capture-fix2: an idle batch slot that keeps its conversation
// and is trimmed must start its K/V residency over (slot_sizing.hpp's slot_trim_restarts_residency).
//
// The 1.3.7 RX 9070 XT soak (mortar, 12-13 10:31:48): "verify batch: layer 27 never rang (an illegal memory access)"
// on slot 1 at cells 18168..18170, backed 19685 = the previous conversation's 19681 tokens + 4 - the batch settle's
// trim of a kept slot (generate.cpp elastic_idle).  A streamed batch slot's K/V page slots live in a VMM range mapped
// for ceil(cells / page_size) page slots (slot_units), on the rule that after a reset the map hands slots out 0, 1, 2..
// in order.  But a turn checkpoint's restore (conversation_checkpoint_restore) keeps the map, so a slot that went on
// from a longer conversation's checkpoint still names page slots - its resident blocks and its clock hand - up to the
// longer one's.  The trim unmapped those; the next conversation read a resident block there or placed a miss at the
// hand there: an unmapped chunk.
//
// This is a model of kv_stream.cu's resolve (the CLOCK sweep from the hand over every carved slot, a hit keeping its
// slot, a miss taking the next free-or-unreferenced one) over a slot pool whose mapped page slots follow the slot's
// grows and trims (chunk-rounded, as slot_units / slot_chunks round them), replaying the soak's sequence of
// conversations.  It pins the invariant (every slot a resolve touches is mapped) with and without the fix.
// CPU, no device, no threads.
#include "saguaro_qfn/core/slot_sizing.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "slot_residency_test: FAIL: %s\n", label); std::exit(1); }
}

constexpr int64_t kPage = 4;             // cells per page slot (one indexer block)
constexpr int64_t kSlots = 8192;         // the carved page slots: --kv-resident 32768 / 4
constexpr int64_t kUnitsPerChunk = 1024; // a 2 MiB chunk of a 2 KiB-per-page-slot array

struct Lcg {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
};

// One streamed QSA state of a batch slot: the residency map + the VMM-mapped page-slot prefix.
struct SlotModel {
    std::vector<int32_t> page_table, slot_block, slot_stamp, slot_ref;
    int64_t hand = 0, epoch = 0;
    int64_t mapped = 0;          // page slots the slot pool maps now
    int64_t slot_cells = 0;      // the session's backed cells
    int64_t bad = 0;             // touches of an unmapped page slot (the crash)
    explicit SlotModel(int64_t blocks) : page_table(blocks, -1), slot_block(kSlots, -1), slot_stamp(kSlots, -1),
                                         slot_ref(kSlots, 0) {}
    static int64_t mapped_for(int64_t cells) {   // slot_units -> whole chunks -> the units they hold
        const int64_t u = std::min<int64_t>(kSlots, (std::max<int64_t>(cells, 1) + kPage - 1) / kPage);
        return std::min<int64_t>(kSlots, (u + kUnitsPerChunk - 1) / kUnitsPerChunk * kUnitsPerChunk);
    }
    void reset() {   // kv_stream_reset: nothing resident, slots free, the hand at 0
        std::fill(page_table.begin(), page_table.end(), -1);
        std::fill(slot_block.begin(), slot_block.end(), -1);
        std::fill(slot_stamp.begin(), slot_stamp.end(), -1);
        std::fill(slot_ref.begin(), slot_ref.end(), 0);
        hand = 0;
    }
    void fit(int64_t cells) {   // session_slot_fit(cells, false): grows only (a grow's fresh chunk is zeroed)
        if (cells <= slot_cells) return;
        slot_cells = cells;
        mapped = std::max(mapped, mapped_for(cells));
    }
    void trim(int64_t cells) {   // session_slot_fit(cells, true): the chunks past `cells` unmapped, the map untouched
        slot_cells = std::min(slot_cells, cells);
        mapped = mapped_for(slot_cells);
    }
    void touch(int64_t sl) { if (sl < 0 || sl >= mapped) ++bad; }
    // resolve_kernel, sequentially: the ascending selection's hits keep their slot, each miss takes one victim from
    // the hand (never one this call uses; a referenced one loses its bit as the hand passes), then the attention reads
    void resolve(const std::vector<int64_t>& sel) {
        ++epoch;
        std::vector<int64_t> miss;
        for (const int64_t b : sel) {
            const int32_t sl = page_table[(size_t) b];
            if (sl >= 0) { slot_stamp[(size_t) sl] = (int32_t) epoch; slot_ref[(size_t) sl] = 1; }
            else miss.push_back(b);
        }
        for (const int64_t b : miss) {
            int64_t scanned = 0;
            for (;; ++scanned) {
                if (scanned >= 3 * kSlots) { std::fprintf(stderr, "slot_residency_test: FAIL: no victim\n"); std::exit(1); }
                const int64_t j = hand;
                hand = (hand + 1) % kSlots;
                if (slot_stamp[(size_t) j] == epoch) continue;
                if (slot_block[(size_t) j] >= 0 && slot_ref[(size_t) j] != 0) { slot_ref[(size_t) j] = 0; continue; }
                if (slot_block[(size_t) j] >= 0) page_table[(size_t) slot_block[(size_t) j]] = -1;
                slot_block[(size_t) j] = (int32_t) b;
                slot_stamp[(size_t) j] = (int32_t) epoch;
                slot_ref[(size_t) j] = 1;
                page_table[(size_t) b] = (int32_t) j;
                touch(j);   // the copy kernel writes the missed block into its slot
                break;
            }
        }
        for (const int64_t b : sel) touch(page_table[(size_t) b]);   // the attention reads every selected block
    }
};

// One decode of `steps` tokens from `cells`: each token selects the newest blocks and a spread of older ones.
void decode(SlotModel& m, Lcg& r, int64_t& cells, int64_t steps) {
    for (int64_t t = 0; t < steps; ++t, ++cells) {
        m.fit(cells + 1);
        const int64_t nb = (cells + kPage) / kPage;   // blocks holding positions [0, cells]
        std::vector<int64_t> sel;
        for (int64_t b = std::max<int64_t>(0, nb - 16); b < nb; ++b) sel.push_back(b);
        for (int i = 0; i < 128; ++i) sel.push_back((int64_t) (r.next() % (uint32_t) nb));
        std::sort(sel.begin(), sel.end());
        sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
        m.resolve(sel);
    }
}

// A conversation admitted from the slot's turn checkpoint at `ckpt` cells (the map kept), its prompt read to `prompt`
// (the read writes the host copy, and a resident block's slot; it resolves nothing), then `steps` decoded tokens,
// then the settle's trim to its tokens + 4 - restarting the residency when the fix says so.
int64_t turn(SlotModel& m, Lcg& r, int64_t prompt, int64_t steps, bool fix) {
    m.fit(prompt + 1);   // adm_prepare's slot_fit(n + 1)
    int64_t cells = prompt;
    decode(m, r, cells, steps);
    const int64_t ids = cells, keep = ids + 4;
    const uint64_t before = (uint64_t) m.mapped;
    m.trim(keep);   // elastic_idle: the kept slot trimmed to its tokens + 4
    if (strata::core::slot_trim_restarts_residency(true, before, (uint64_t) m.mapped, INT64_MAX, INT64_MAX) && fix)
        m.reset();
    return ids;
}

// The soak's slot 1: conversations of the four agents through one batch slot, every one resumed from the 11440-token
// system-prompt checkpoint, lengths as the log has them (... 21012 + 224, 19234 + 448, then 17961 + 207 crashed).
int64_t replay(bool fix) {
    constexpr int64_t kMax = 1 << 20;
    SlotModel m(kMax / kPage);
    Lcg r{12345};
    m.reset();   // the slot's first admission read from 0: session_zero
    (void) turn(m, r, 20981, 300, fix);
    (void) turn(m, r, 21012, 224, fix);
    const int64_t before_c = m.bad;
    check(before_c == 0, "the conversations up to the longest touch only mapped page slots");
    (void) turn(m, r, 19234, 448, fix);
    check(m.slot_cells == 19234 + 448 + 4, "the settle's trim leaves the slot backed for its tokens + 4 (the log's 19685)");
    (void) turn(m, r, 17961, 207, fix);   // the crashing turn: cells up to 18168
    return m.bad;
}

}  // namespace

int main() {
    using strata::core::slot_trim_restarts_residency;
    // the rule: only a kept conversation, and only when the trim gave VRAM or follow cells back
    check(slot_trim_restarts_residency(true, 100, 50, INT64_MAX, INT64_MAX), "a kept slot whose VRAM shrank restarts");
    check(slot_trim_restarts_residency(true, 100, 100, 9000, 4000), "a kept slot whose page table shrank restarts");
    check(!slot_trim_restarts_residency(true, 100, 100, 9000, 9000), "a trim that gave nothing back keeps the map");
    check(!slot_trim_restarts_residency(true, 100, 120, INT64_MAX, INT64_MAX), "a grow keeps the map");
    check(!slot_trim_restarts_residency(false, 100, 50, 9000, 4000), "a dropped conversation is zeroed instead");

    // one conversation from a reset: the in-order rule holds - nothing past ceil(cells / page_size) is touched
    {
        SlotModel m(262144);
        Lcg r{7};
        m.reset();
        int64_t cells = 12000;
        m.fit(cells + 1);
        decode(m, r, cells, 2000);
        check(m.bad == 0, "a single conversation since a reset stays inside its mapped page slots");
        int64_t top = -1;
        for (int64_t s = 0; s < kSlots; ++s) if (m.slot_block[(size_t) s] >= 0) top = s;
        check(top < (cells + kPage - 1) / kPage, "its highest page slot is under ceil(cells / page_size)");
    }

    // the soak's sequence: the trimmed kept slot names unmapped page slots (the crash) - and not with the fix
    const int64_t bad_old = replay(false);
    check(bad_old > 0, "without the restart the shorter conversation touches page slots the trim unmapped");
    const int64_t bad_new = replay(true);
    check(bad_new == 0, "with the restart every page slot a resolve touches is mapped");

    std::printf("slot_residency_test: OK (%d checks; the old sequence touched %lld unmapped page slots)\n", checks,
                (long long) bad_old);
    return 0;
}
