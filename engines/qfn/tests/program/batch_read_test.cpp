// batch_read.hpp: the pieces of a --batch prompt read, where the concurrent read runs (synthetic: no model, no GPU).
#include "saguaro_qfn/program/batch_read.hpp"

#include <cstdio>
#include <cstring>
#include <iterator>
#include <vector>

using strata::program::batch_read_piece;
using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
using strata::program::piped_decode_budget_ms;
using strata::program::piped_read_lead_in;
using strata::program::piped_read_piece;
using strata::program::admit_turn_cut;
using strata::program::prompt_tail_read_end;
using strata::program::beside_chunk;
using strata::program::group_pads_reading;
using strata::program::slot_read_serial;
using strata::program::SlotReadSetup;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // no --batch, or the pipelined groups: one run
    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);
    // one GPU: a chunk per piece, whether or not a slot decodes (the yield point is the chunk boundary)
    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 2048);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2048);
    // layer split with slots decoding: a chunk per piece as before
    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);
    // layer split, nobody decoding: pieces of 8 chunks - the BYIELD of a shorter request can be taken (it was one run)
    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);
    // SAGUARO_BATCH_YIELD_CHUNKS=0 keeps the old single run
    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);
    // a degenerate chunk never gives a zero piece
    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 1);
    // a piece is always a multiple of the chunk
    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);
    // beside_chunk (PLAN gate-read-stall (b), MANAGER FINDING 12-08 13:20): the chunk a read beside live slots
    // takes - ~1 s at the host's measured read rate, floored, never above the chunk (the GLM precedent's rule)
    CHECK(beside_chunk(16384, 5120.0) == 5120);         // mortar's rate: a 16K chunk at ~5120 tok/s -> ~1 s
    CHECK(beside_chunk(8192, 767.0) == 767);            // Paul's P40 rate: the 8192 chunk at ~767 tok/s -> ~1 s
    CHECK(beside_chunk(16384, 0.0) == 512);             // unmeasured: the conservative default (the floor)
    CHECK(beside_chunk(16384, -1.0) == 512);            // (a negative rate is unmeasured too)
    CHECK(beside_chunk(800, 100000.0) == 800);          // the cap above the chunk: the chunk stands
    CHECK(beside_chunk(100, 100000.0) == 100);          // (never above the chunk, floor or no floor)
    CHECK(beside_chunk(16384, 10.0) == 512);            // the floor: a chunk under it trades cost for gaps
    CHECK(beside_chunk(16384, 5120.0, 500.0) == 2560);  // a ~0.5 s budget halves the cap
    CHECK(beside_chunk(0, 5120.0) == 1);                // (a degenerate chunk guarded as 1)
    // concurrent_read_off (SAGUARO_PIPED_CONCURRENT): runs with nothing set; each setting alone keeps it off, named
    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));   // a reason of its own
    }
    CHECK(same(named[0], "SAGUARO_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));
    // with several, the first in the struct's order is named
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }
    // piped_read_piece (#1906): off -> one run; whole chunks, at least one, at most 32
    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);      // rounded down to whole chunks
    CHECK(piped_read_piece(4096, 8192) == 8192);        // never below one chunk
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);             // chunk 0 guarded as 1 (and the cap applies)
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);   // the header's rule
    // piped_decode_budget_ms: share x piece, capped, floored; negatives are 0
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);   // no cap
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);
    // piped_read_lead_in: on, beside decoding slots, within 1000 ms + the budget of the previous piecewise read's end
    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    // slot_read_serial (PLAN-p3-delete-solo-session): every admission reads into its slot; beside the decoding
    // slots unless a concurrent-read blocker or a missing PLE scratch makes the slots wait for it - named
    {
        SlotReadSetup s;
        CHECK(slot_read_serial(s) == nullptr);
        SlotReadSetup r = s; r.conc_off = "x"; CHECK(std::strcmp(slot_read_serial(r), "x") == 0);
        SlotReadSetup p = s; p.ple_scratch = false; CHECK(slot_read_serial(p) != nullptr);
        SlotReadSetup b2 = p; b2.conc_off = "y"; CHECK(std::strcmp(slot_read_serial(b2), "y") == 0);   // the first named
        // the staged source (Paul's GGUF in place) is a serial setup, not a refusal and not the old way
        ConcurrentReadSetup cs; cs.staged_source = true;
        SlotReadSetup st = s; st.conc_off = concurrent_read_off(cs);
        CHECK(slot_read_serial(st) != nullptr);
    }
    // admit_turn_cut: the last turn token after resume; a short trailing turn of the tail role moves it back
    {
        const std::vector<int32_t> ids = {1, 9, 2, 3, 9, 4, 5, 9, 7, 6};
        CHECK(admit_turn_cut(ids, 0, 9, -1) == 7);
        CHECK(admit_turn_cut(ids, 7, 9, -1) == -1);            // none after resume
        CHECK(admit_turn_cut(ids, 0, -1, -1) == -1);
        CHECK(admit_turn_cut(ids, 0, 9, 7) == 7);              // the turn before it (4) is not the tail role
        const std::vector<int64_t> t = {1, 9, 2, 9, 4, 3, 9, 8};
        CHECK(admit_turn_cut(t, 0, 9, 7) == 6);                // turn 6's predecessor turn 3 is not the tail role
        const std::vector<int64_t> u = {1, 9, 2, 9, 7, 9, 8};
        CHECK(admit_turn_cut(u, 0, 9, 7) == 3);                // the turn before 5 is the tail role's: moved to 3
        CHECK(admit_turn_cut(u, 3, 9, 7) == 5);                // not past resume
    }
    // prompt_tail_read_end (PR #55): the last tokens go through the slot's windows, a picture cell never does
    {
        constexpr int64_t PAD = 248056;
        const std::vector<int32_t> text = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        CHECK(prompt_tail_read_end(text, 6, 5, false, false, true, 4, 8, (int32_t) PAD) == 6);   // text, tail fits the lane
        CHECK(prompt_tail_read_end(text, 0, 5, false, false, true, 4, 8, (int32_t) PAD) == 5);   // text, tail past the turn cut fits a window
        CHECK(prompt_tail_read_end(text, 0, 5, false, false, true, 4, 4, (int32_t) PAD) == 9);   // past the turn cut too long: prompt path
        CHECK(prompt_tail_read_end(text, 6, 5, false, false, false, 4, 8, (int32_t) PAD) == 9);  // no lane reads: prompt path
        CHECK(prompt_tail_read_end(text, 6, -1, false, false, true, 4, 8, (int32_t) PAD) == 6);  // no turn cut: the lane form stands
        std::vector<int32_t> pic = text; pic[3] = (int32_t) PAD;   // a picture before the turn cut
        CHECK(prompt_tail_read_end(pic, 0, 5, true, true, true, 4, 8, (int32_t) PAD) == 5);     // text after it: windows
        CHECK(prompt_tail_read_end(pic, 0, 5, true, false, true, 4, 8, (int32_t) PAD) == 9);    // slot_rope off: prompt path
        std::vector<int32_t> pic2 = text; pic2[7] = (int32_t) PAD; // a picture after the turn cut
        CHECK(prompt_tail_read_end(pic2, 0, 5, true, true, true, 4, 8, (int32_t) PAD) == 9);    // the tail holds a picture
        std::vector<int32_t> pic3 = text; pic3[2] = (int32_t) PAD; pic3[8] = (int32_t) PAD;
        CHECK(prompt_tail_read_end(pic3, 6, 5, true, true, true, 4, 8, (int32_t) PAD) == 9);    // resume past the cut, picture in the tail
        CHECK(prompt_tail_read_end(pic, 6, 5, true, true, true, 4, 8, (int32_t) PAD) == 9);     // resume past the cut: the turn form does not apply
        CHECK(prompt_tail_read_end(pic, 0, 5, true, true, true, 4, 4, (int32_t) PAD) == 9);     // tail past the cut too long
        CHECK(prompt_tail_read_end(text, 10, 5, false, false, true, 4, 8, (int32_t) PAD) == 9); // resume at the end: no slice past the prompt
        CHECK(prompt_tail_read_end({}, 0, -1, false, false, true, 4, 8, (int32_t) PAD) == -1);  // empty prompt
    }
    // group_pads_reading: a reading slot below an active one would be a pad row
    {
        const bool a1[4] = {false, false, true, false}, r1[4] = {false, true, false, false};
        CHECK(group_pads_reading(a1, r1, 4));
        const bool a2[4] = {true, false, false, false}, r2[4] = {false, true, false, false};
        CHECK(!group_pads_reading(a2, r2, 4));
        const bool a3[1] = {false}, r3[1] = {true};
        CHECK(!group_pads_reading(a3, r3, 1));
    }
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
