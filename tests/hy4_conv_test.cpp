// saguaro-hy4's saved conversation files (src/hy4/hy4_conv.hpp, Model::state_save / state_load; no GPU): the
// window the file carries (save_lo / resume_ok), the header gate a start puts on it (load_ok) and the streamed
// layout's round trip - a layer whose rows stand in pinned memory, in the newest spill tier's tagged slots and
// on the spill drive at once is gathered into the file's position order by row_src and scattered back by
// vram_ring_start / host_tier_start, whole or as a prefix, every row back where a read of the restored start
// will find it.  The engine's own invariants hold by construction (sp_plan rounds the tier to 64 positions, a
// conversation's rows are stored before its end saves, ring >= window + chunk); the test drives the header's
// arithmetic against a slot-by-slot model, as hy4_ring_test.cpp drives hy4_ring.hpp - and the serve loop's
// displacement decision (save_on_displace: the conversation a new chat drops gets its file even when a loaded
// drafter left rejected drafts' rows in the caches past it).
#include "../src/hy4/hy4_conv.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

using namespace hy4::conv;

// save_lo: the first position the file's ring rows may start at - the rings hold [max(ring_lo, end - rows), end),
// so every position from save_lo up is held and the one below (if it exists) is not.
int save_lo_area() {
    std::mt19937 rng(2);
    for (int run = 0; run < 5000; ++run) {
        const int64_t rows = 1 + (int64_t) (rng() % 200), end = (int64_t) (rng() % 600);
        const int64_t ring_lo = (int64_t) (rng() % (end + 1));
        const int64_t lo = save_lo(ring_lo, end, rows);
        CHECK(lo >= ring_lo && lo >= std::max<int64_t>(0, end - rows) && lo <= end);
        for (int64_t p = lo; p < end; ++p) CHECK(p >= ring_lo && p >= end - rows);
        if (lo > 0) CHECK(lo - 1 < ring_lo || lo - 1 < end - rows);   // (the tightest lower bound)
    }
    return 0;
}

// load_ok against its conditions straight, and the edges a real folder produces: the whole file (n == n_file),
// a prefix, a file whose ring rows are more than the start's ring, md at the file's length and above the
// read-back length (a file saved while the drafter drafted, read back shorter - the load clamps the mark), an
// unknown flag.
int load_ok_area() {
    const int64_t L = 12, X = 100000, R = 96;
    CHECK(load_ok(100, 100, 40, L, 0, 0, L, X, R));
    CHECK(load_ok(64, 100, 40, L, 50, kFlagMtp, L, X, R));   // (a prefix, the file saved with a drafter)
    CHECK(!load_ok(101, 100, 40, L, 0, 0, L, X, R));         // (more than the file holds)
    CHECK(!load_ok(100, 100, 40, L + 1, 0, 0, L, X, R));     // (another model's layer count)
    CHECK(!load_ok(X + 1, X + 1, 0, L, 0, 0, L, X, R));      // (past this start's context)
    CHECK(!load_ok(100, 100, 3, L, 0, 0, L, X, R));          // (ring rows more than the ring: 97 > 96)
    CHECK(load_ok(100, 100, 4, L, 0, 0, L, X, R));           // (exactly the ring)
    CHECK(!load_ok(100, 100, 40, L, 0, kFlagMtp << 4, L, X, R));   // (a flag this reader does not know)
    CHECK(load_ok(100, 100, 40, L, 100, kFlagMtp | kFlagMtpSwa, L, X, R));   // (a sliding-window block: known)
    CHECK(!load_ok(100, 100, 40, L, 0, kFlagMtpSwa, L, X, R));     // (the block's swa bit without the block)
    CHECK(!load_ok(100, 100, 40, L, 101, kFlagMtp, L, X, R));      // (md past the file's length: a damaged header)
    CHECK(load_ok(100, 100, 40, L, 100, kFlagMtp, L, X, R));       // (md at it: every row the drafter kept)
    CHECK(load_ok(64, 100, 40, L, 100, kFlagMtp, L, X, R));   // (md above a prefix's n: a file saved while the
    CHECK(load_ok(64, 100, 40, L, 90, kFlagMtp, L, X, R));    //  drafter drafted - the load clamps the mark)
    CHECK(!load_ok(0, 100, 40, L, 0, 0, L, X, R));
    CHECK(!load_ok(100, 0, 0, L, 0, 0, L, X, R));
    return 0;
}

// resume_ok against the file itself: its ring rows are [lo, N); a forward at the prefix n reads the window
// [max(0, n - back), n) - it can be taken exactly when every one of those positions stands in the file.
int resume_area() {
    std::mt19937 rng(3);
    long long taken = 0, refused = 0;
    for (int run = 0; run < 5000; ++run) {
        const int64_t back = 1 + (int64_t) (rng() % 40), N = 1 + (int64_t) (rng() % 400);   // (the packs' windows:
        // at least one position - with none the engine's gate is one stricter than an empty window needs)
        const int64_t lo = (int64_t) (rng() % (N + 1)), n = 1 + (int64_t) (rng() % (N + 1));
        bool all = true;
        for (int64_t q = std::max<int64_t>(0, n - back); q < n; ++q) all = all && q >= lo;   // (in [lo, N))
        CHECK(resume_ok(n, lo, back) == all);
        resume_ok(n, lo, back) ? ++taken : ++refused;
    }
    CHECK(taken > 0 && refused > 0);
    return 0;
}

// row_src: the tier's tag says RAM, the drive's mark says drive, neither says gone.
int row_src_area() {
    for (int64_t p = 0; p < 64; ++p) {
        CHECK(row_src(p, p, 0) == RowSrc::Ram);                 // (tagged in the tier: RAM, mark or no mark)
        CHECK(row_src(p, p, p + 1) == RowSrc::Ram);
        CHECK(row_src(-1, p, p + 1) == RowSrc::Drive);
        CHECK(row_src(p + 8, p, p + 1) == RowSrc::Drive);       // (the slot carries a newer position)
        CHECK(row_src(-1, p, p) == RowSrc::Gone);               // (not tagged, not below the mark)
    }
    return 0;
}

// A streamed layer's layout, no CUDA: rows[p] is the row of position p anywhere it stands.  The save gathers
// [0, n) by row_src (the tier's tags ht, the drive below done); the load scatters the file (whole, or its first
// np positions) back over a fresh start: the newest tier's slots from host_tier_start with their tags and the
// host-index map, the drive below it, and the VRAM ring from vram_ring_start with its tags.
struct Layout {
    int64_t n, res, hres;
    std::vector<int64_t> rows;   // (the position's row - the byte its round trip must return)
    // the save side: a spilled layer's truth (the tier's tags, the drive's mark)
    std::vector<int64_t> ht;
    int64_t done = 0;
};

// the save's gather: the file's rows in position order, false where a row stands neither in RAM nor on the drive
bool gather(const Layout& L, std::vector<int64_t>& file, bool* gone) {
    file.assign((size_t) L.n, -7);
    *gone = false;
    for (int64_t p = 0; p < L.n; ++p) {
        const RowSrc src = row_src(L.ht[(size_t) (p % L.hres)], p, L.done);
        if (src == RowSrc::Gone) { *gone = true; return false; }
        if (src == RowSrc::Ram) file[(size_t) p] = L.rows[(size_t) p];   // (the tier's slot p % hres)
        else file[(size_t) p] = L.rows[(size_t) p] ^ (int64_t) 0x5555555500000000ull;   // (read off the drive)
    }
    return true;
}

// the load's scatter of the file's first np rows into a fresh start
void scatter(const std::vector<int64_t>& file, int64_t np, int64_t res, int64_t hres, std::vector<int64_t>& tier,
             std::vector<int64_t>& drive, std::vector<int64_t>& ht, std::vector<int64_t>& hx,
             std::vector<int64_t>& ring, std::vector<int64_t>& tag) {
    tier.assign((size_t) hres, -1); drive.assign((size_t) np, -1); ht.assign((size_t) hres, -1);
    hx.assign((size_t) np, -1); ring.assign((size_t) std::max<int64_t>(res, 1), -1); tag.assign((size_t) res, -1);
    const int64_t t0 = host_tier_start(np, hres), v0 = vram_ring_start(np, res);
    for (int64_t p = 0; p < np; ++p) {
        const int64_t row = file[(size_t) p];
        const int64_t slot = p % hres;
        if (p < t0) drive[(size_t) p] = row;
        else {
            tier[(size_t) slot] = row;
            ht[(size_t) slot] = p;
            hx[(size_t) p] = slot;
        }
        if (p >= v0) {
            ring[(size_t) (p % res)] = row;
            tag[(size_t) (p % res)] = p;
        }
    }
}

int streamed_area() {
    std::mt19937 rng(1274);
    long long gathered = 0, gone = 0;
    for (int run = 0; run < 2000; ++run) {
        Layout L;
        L.n = 1 + (int64_t) (rng() % 300);
        L.res = 16 + (int64_t) (rng() % 64) * 64;
        L.hres = 64 + (int64_t) (rng() % 3) * 64;   // (the engine's tier: a multiple of 64, sp_plan rounds it)
        L.rows.resize((size_t) L.n);
        for (int64_t p = 0; p < L.n; ++p) L.rows[(size_t) p] = (int64_t) (0x100000000ull * (uint64_t) p + 7);
        // (the truth of a conversation read to its end: the tier holds the newest hres positions, the drive below
        //  them - and sometimes a stale tag left by a rewind, which row_src must read as the drive's)
        L.ht.assign((size_t) L.hres, -1);
        const int64_t t0 = host_tier_start(L.n, L.hres);
        for (int64_t p = t0; p < L.n; ++p) L.ht[(size_t) (p % L.hres)] = p;
        L.done = t0;
        if (rng() % 4 == 0 && t0 > 0) {   // (a slot the tier reused after a rewind: its tag names a newer position)
            const int64_t p = (int64_t) (rng() % (uint64_t) t0);
            L.ht[(size_t) (p % L.hres)] = p + L.hres;
        }
        std::vector<int64_t> file;
        bool g = false;
        if (!gather(L, file, &g)) { CHECK(g); ++gone; continue; }
        CHECK(!g);
        for (int64_t p = 0; p < L.n; ++p) {
            const bool ram = L.ht[(size_t) (p % L.hres)] == p;
            CHECK(ram ? file[(size_t) p] == L.rows[(size_t) p]
                      : file[(size_t) p] == (L.rows[(size_t) p] ^ (int64_t) 0x5555555500000000ull));
        }
        // the round trip: whole, or a prefix that resume_ok would take (the ring gate being the engine's)
        for (int round = 0; round < 2; ++round) {
            const int64_t np = round == 0 ? L.n : 1 + (int64_t) (rng() % (uint64_t) L.n);
            std::vector<int64_t> tier, drive, ht, hx, ring, tag;
            scatter(file, np, L.res, L.hres, tier, drive, ht, hx, ring, tag);
            const int64_t lt0 = host_tier_start(np, L.hres), lv0 = vram_ring_start(np, L.res);
            for (int64_t p = 0; p < np; ++p) {
                const int64_t want = file[(size_t) p];
                if (p >= lt0) {   // (in the tier where a read names it: slot, tag and host-index)
                    CHECK(ht[(size_t) (p % L.hres)] == p && hx[(size_t) p] == p % L.hres);
                    CHECK(tier[(size_t) (p % L.hres)] == want);
                } else {
                    CHECK(drive[(size_t) p] == want);
                    CHECK(ht[(size_t) (p % L.hres)] != p && hx[(size_t) p] == -1);
                }
                if (p >= lv0) CHECK(tag[(size_t) (p % L.res)] == p && ring[(size_t) (p % L.res)] == want);
                else CHECK(tag[(size_t) (p % L.res)] != p);   // (a slot a newer position took, or empty: a read
                //                                                     of p misses the ring and finds the host row)
            }
        }
        ++gathered;
    }
    // (a gone row is said, not written: the save reports and the caller keeps the caches)
    for (int64_t p = 0; p < 32; ++p) {
        CHECK(row_src(-1, p, p) == RowSrc::Gone);
    }
    CHECK(gathered > 0 && gone >= 0);
    return 0;
}

// mtp_valid: the drafter's mark cuts the rows the file may carry; a file without a drafter says 0 and the next
// draft step re-derives from the head ring.
int mtp_area() {
    CHECK(mtp_valid(0, 100) == 0);
    CHECK(mtp_valid(40, 100) == 40);
    CHECK(mtp_valid(160, 100) == 100);
    return 0;
}

// save_on_displace: the serve loop's displacement decision (the card's gap - with a drafter loaded an answer that
// ends on a step with a rejected draft leaves those drafts' rows in the caches, so end runs past the conversation,
// and the save of exactly that conversation must go through; without a drafter end tracks it exactly).
int displace_area() {
    // the card's two runs: 3,005 prompt + 45 answer tokens, the short chat sharing the first 3
    CHECK(save_on_displace(3, 3050, 3050, 256, false));    // (control: no drafter, end at the conversation)
    CHECK(save_on_displace(3, 3050, 3052, 256, false));    // (the card's run: two rejected drafts' rows past it)
    CHECK(save_on_displace(3, 3050, 3072, 256, false));    // (a step's worth of stale rows - still the save)
    CHECK(!save_on_displace(3, 3050, 3049, 256, false));   // (the caches hold less than the list claims: nothing)
    CHECK(!save_on_displace(3, 3050, 3050, 256, true));    // (a picture in the caches: never saved)
    // worth a file: at least min_tokens long, and the request leaves more than half that behind unused
    CHECK(save_on_displace(0, 256, 256, 256, false));
    CHECK(!save_on_displace(0, 255, 255, 256, false));
    CHECK(!save_on_displace(0, 53, 53, 256, false));       // (the displacing short chat itself: not saved)
    CHECK(save_on_displace(2921, 3050, 3052, 256, false));   // (from + 128 = 3049 < 3050: worth it)
    CHECK(!save_on_displace(2922, 3050, 3052, 256, false));  // (from + 128 = 3050: the request continues it - no save)
    CHECK(!save_on_displace(0, 0, 0, 256, false));           // (nothing in the caches)
    CHECK(save_on_displace(0, 300, 300, 1, false));          // (SAGUARO_HY4_SLOT_MIN=1: slot_keep_test's small folders)
    // against the serve loop's condition straight, over the card's shapes and random ones: equality held where
    // it holds, and the drafter's stale rows (end ahead) are taken while an end behind is still refused
    std::mt19937 rng(1802);
    long long saved = 0, kept = 0;
    for (int run = 0; run < 5000; ++run) {
        const int64_t from = (int64_t) (rng() % 400);
        const int64_t state = (int64_t) (rng() % 600);
        const int64_t end = state + (int64_t) (rng() % 65) - 32;   // (stale rows ahead, or an end behind)
        const int64_t min = 1 + (int64_t) (rng() % 3) * 128;
        const bool pics = rng() % 4 == 0;
        const bool want = !pics && from + min / 2 < state && state >= min && state <= end;
        CHECK(save_on_displace(from, state, end, min, pics) == want);
        want ? ++saved : ++kept;
    }
    CHECK(saved > 0 && kept > 0);
    return 0;
}

}  // namespace

int main() {
    CHECK(save_lo_area() == 0);
    CHECK(load_ok_area() == 0);
    CHECK(resume_area() == 0);
    CHECK(row_src_area() == 0);
    CHECK(streamed_area() == 0);
    CHECK(mtp_area() == 0);
    CHECK(displace_area() == 0);
    std::printf("hy4_conv_test: ok (save_lo, the header gate, the resume window, the streamed gather and scatter, "
                "the drafter's rows, the displacement decision)\n");
    return 0;
}
