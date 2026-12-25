// admit_room.hpp: a request within the context is refused for memory only when nothing can make room.  The machine is
// the one of the 12-25 refusals: 32 GB RAM (4 GiB kept free for the system), two slots, one K/V copy of 10,560 bytes a
// cell that grows in steps of 32,768 cells, turn saves that hold their RAM until they are written.
// The server's side is qfn_engine.py's _leave_slot: a refusal is tried again 2 s later, the third in a row that says
// nothing can give ends the request.
#include "admit_room.hpp"
#include "saguaro_qfn/program/host_give_wait.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ar = strata::program::admit_room;

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

constexpr double kGiB = 1073741824.0;
constexpr int64_t kStep = 32768;
constexpr double kReserve = 4.0;
double gib(int64_t cells) { return (double) cells * 10560.0 / kGiB; }
int64_t steps(int64_t cells) { return (cells + kStep - 1) / kStep * kStep; }

struct Slot {
    int64_t tokens = 0, pinned = kStep;   // what it holds, the cells its host copy backs
    double vram_mib = 0;                  // what it holds of the card's slot budget
    bool active = false, queued = false, saved = false;
    double t0 = 0;
};
struct Save { double bytes; double due_s; int slot; };   // a turn save: due_s from now

struct Machine {
    double avail = 0;                     // MemAvailable, GiB
    double budget_mib = 1e9;              // the card's free slot budget (the expert cache at its minimum)
    double write_gib_s = 0.5;
    std::vector<Slot> slot;
    std::vector<Save> saves;
    double kept_in_ram = 0;               // the conversation cache's one entry
    bool share_live = false;
    int source = -1;                      // the slot the prompt starts from
    std::vector<int> parked;
    bool host_refused = false, lost = false;
    int gives = 0;

    // the host copy first grows, then the card's part; a refusal keeps what was backed so far
    bool fit(int b, int64_t cells) {
        Slot& s = slot[(size_t) b];
        host_refused = false;
        const double lack = gib(std::max<int64_t>(steps(cells) - s.pinned, 0));
        if (lack > 0) {
            if (avail < lack + kReserve) { host_refused = true; return false; }
            avail -= lack;
            s.pinned = steps(cells);
        }
        const double want = (double) cells * 0.0045 - s.vram_mib;   // MiB
        if (want > budget_mib) return false;
        if (want > 0) { budget_mib -= want; s.vram_mib += want; }
        return true;
    }
    int give(int b) {
        ++gives;
        ar::GiveHooks h;
        h.busy = [&] { return share_live; };
        h.host_short = [&] { return host_refused; };
        h.land_saves = [&] { for (Save& s : saves) s.due_s = std::min(s.due_s, 0.0); };
        h.idle_ram = [&] { return false; };
        h.pick = [&](bool source_too) {
            std::vector<strata::program::HostGiveCand> cc;
            for (size_t i = 0; i < slot.size(); ++i)
                cc.push_back({(int) i, slot[i].active || (!source_too && (int) i == source),
                              slot[i].pinned > kStep || slot[i].vram_mib > 1, slot[i].queued, slot[i].t0});
            return strata::program::host_give_pick(cc, b);
        };
        h.park = [&](int j) {
            Slot& s = slot[(size_t) j];
            bool on_way = false;
            for (Save& v : saves) if (v.slot == j) { v.due_s = 0; on_way = true; }
            lost = lost || !(on_way || s.saved);
            avail += gib(s.pinned - kStep);
            budget_mib += s.vram_mib;
            s = Slot{};
            parked.push_back(j);
            return true;
        };
        h.evict_saved = [&] {
            if (kept_in_ram <= 0) return false;
            avail += kept_in_ram;
            kept_in_ram = 0;
            return true;
        };
        h.saves_pending = [&] { return !saves.empty(); };
        return ar::give_one(h);
    }
    ar::Room admit(int b, int64_t cells) {
        return ar::make_room([&] { return fit(b, cells); }, [&] { return give(b); });
    }
    void pass(double s) {   // the writer lands what is due, one save at a time
        while (s > 0 && !saves.empty()) {
            Save& v = saves.front();
            if (v.due_s > 0) { const double w = std::min(s, v.due_s); for (Save& x : saves) x.due_s -= w; s -= w; continue; }
            const double w = std::min(s, v.bytes / write_gib_s);
            v.bytes -= w * write_gib_s;
            landed += w * write_gib_s;
            s -= w;
            if (v.bytes <= 1e-9) { avail += landed; landed = 0; saves.erase(saves.begin()); }
        }
    }
    double landed = 0;
};

struct Answer { bool ok = false; int refusals = 0; double waited_s = 0; };
Answer request(Machine& m, int b, int64_t cells) {
    Answer a;
    int in_a_row = 0;
    for (; a.waited_s < 600; a.waited_s += 2) {
        const ar::Room r = m.admit(b, cells);
        if (r == ar::Room::backed) { a.ok = true; return a; }
        ++a.refusals;
        if (r == ar::Room::none && ++in_a_row == 3) return a;
        m.pass(2);
    }
    return a;
}

}  // namespace

int main() {
    {   // 12-25 10:03: 98,895 tokens beside an idle conversation of 162,824, 3.14 GiB available, 2.63 GiB of saves
        Machine m;
        m.avail = 3.14;
        m.slot = {{162824, steps(162824), 512, false, false, true, 1}, {0, 98304, 0, false, false, false, 2}};
        m.saves = {{1.60, 110, 0}, {1.03, 118, 1}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok);
        CHECK(a.waited_s == 0);                    // the idle conversation's room is enough at once
        CHECK(m.parked == std::vector<int>{0});
        CHECK(!m.lost);
    }
    {   // 12-25 10:17: 141,152 tokens beside an idle 197,401, short by 0.01-0.19 GiB only
        Machine m;
        m.avail = 4.13;
        m.slot = {{197401, steps(197401), 512, false, false, true, 1}, {0, 131072, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 141153);
        CHECK(a.ok && a.refusals == 0);
        CHECK(m.parked == std::vector<int>{0});
    }
    {   // parking is not enough until the neighbour's save, still in flight, has landed (10:16:57's shape)
        Machine m;
        m.avail = 2.80;
        m.slot = {{98000, 98304, 300, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        m.saves = {{2.00, 115, 0}};
        const Answer a = request(m, 1, 141153);
        CHECK(a.ok);
        CHECK(a.refusals > 0 && a.waited_s < 20);  // written now, not after its 120 s delay
        CHECK(!m.lost);
    }
    {   // a slow disk: the save needs longer than three tries
        Machine m;
        m.avail = 3.0;
        m.write_gib_s = 0.1;
        m.slot = {{0, kStep, 0, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        m.saves = {{2.6, 60, 0}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok && a.refusals > 3 && a.waited_s < 40);
    }
    {   // the card's budget a few MiB short with RAM to spare: the idle neighbour gives there too
        Machine m;
        m.avail = 12;
        m.budget_mib = 441;                        // 98,896 cells ask 445
        m.slot = {{60000, 65536, 270, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok && a.refusals == 0);
        CHECK(m.parked == std::vector<int>{0});
    }
    {   // two requests wait: neither takes the other's slot, both are answered once the running one ends
        Machine m;
        m.avail = 4.5;
        m.slot = {{150000, 163840, 600, true, false, true, 1}, {0, kStep, 0, false, true, false, 2},
                  {0, kStep, 0, false, true, false, 3}, {90000, 98304, 400, false, false, true, 4}};
        CHECK(m.admit(1, 98896) == ar::Room::backed);      // the idle slot 3 gave
        CHECK(m.parked == std::vector<int>{3});
        m.slot[1].active = true;
        CHECK(m.admit(2, 98896) == ar::Room::none);        // everything left is running or waiting itself
        CHECK(m.parked.size() == 1);
        m.slot[0].active = false;                          // the running one ends: idle now
        CHECK(request(m, 2, 98896).ok);
        CHECK(m.parked == (std::vector<int>{3, 0}));
    }
    {   // the slot the prompt starts from goes last - but it does go before a refusal
        Machine m;
        m.avail = 4.1;
        m.source = 0;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2},
                  {90000, 98304, 400, false, false, true, 3}};
        CHECK(request(m, 1, 60000).ok);
        CHECK(m.parked == std::vector<int>{2});
        CHECK(request(m, 1, 160000).ok);
        CHECK(m.parked == (std::vector<int>{2, 0}));
    }
    {   // something in flight is "not now", never "nothing"
        Machine m;
        m.avail = 3.9;
        m.share_live = true;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        CHECK(m.admit(1, 98896) == ar::Room::later);
        CHECK(m.parked.empty());
    }
    {   // the last resort: alone, no saves, nothing kept, and it does not fit - refused, after three tries
        Machine m;
        m.avail = 4.5;
        m.slot = {{0, kStep, 0, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 200000);
        CHECK(!a.ok && a.refusals == 3);
        CHECK(m.gives < 10);
    }
    // a grow to the next step that RAM refuses still takes what the host copy backs already, so the next token does not
    // ask again
    CHECK(ar::grow_fallback(1000, 5096, 4000) == 4000);
    CHECK(ar::grow_fallback(1000, 5096, 32768) == 5096);
    CHECK(ar::grow_fallback(1000, 5096, 900) == 1000);
    CHECK(ar::grow_fallback(1000, 5096, -1) == 1000);

    std::printf("admit_room_test: %d of %d checks failed\n", fails, checks);
    return fails ? 1 : 0;
}
