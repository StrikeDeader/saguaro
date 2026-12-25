// @rule MEM-5
// @rule MEM-6
// @rule MEM-7
// @rule SCHED-3
// @rule CTX-1
// @rule CTX-2
// tests/ds4_broker_test.cpp - the DS4 Broker driver's CPU unit test (PLAN-p7-ds4-port-3 step 2;
// DESIGN-p7-ds4 pieces 3-5, 10): the driver over fake engine hooks - no GPU, no CUDA, no engine
// (the broker_test / grow_path_test pattern).  What it pins: claims at admission (MEM-6: the claim
// is booked, the pool backs), the admitting conversation is never its own victim (F-A: the default
// path's k != s at el_idle_victim), growth inside the claim never asks the broker (MEM-6),
// kNeedsRoom
// goes to the Broker's table walk with the compiled table's victim order (MEM-7: rank 3 before
// rank 6 whatever the costs; a RUNNING conversation is never a victim - MEM-5), the waits are waits
// (D-001/CTX-1: kWait, kWaitVision under an in-flight loan - never a refusal), the only end is
// kAtMaxContext (CTX-2), the settle's give-back (idle conversations past keep_recent through
// Broker::settle, the tail surplus with the compiled band, regrow after), and the growth queue
// (piece 10: post from the asker's side, answered by quiet_point).
#include "ds4_broker.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace maya::ds4;
using saguaro::mem::Where;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The fake engine: the pool's books (per card: free granule bytes, the expert tail's reach and
// surplus), the conversations' books (idle? ms idle? use clock? held bytes per card) and the call
// log.  The books are self-consistent the way the pool's are: a release puts the conversation's
// granules back in the free list, a take moves the tail's bytes in, a give-back takes them out.
struct Fake {
    int n_devs = 1;
    int nseqs = 3;
    std::vector<size_t> free_bytes;      // [dev] the pool's free list (bytes)
    std::vector<size_t> tail_releasable; // [dev] the expert tail's takeable bytes (above its floor)
    std::vector<size_t> tail_surplus;    // [dev] what pool_surplus answers (the pool's surplus)
    std::vector<size_t> last_band;       // [dev] the band pool_surplus was last asked with
    std::vector<size_t> conv_held;       // [conv * n_devs + dev] the conversation's held bytes
    std::vector<bool> conv_idle;
    std::vector<double> conv_idle_ms;
    std::vector<uint64_t> conv_used;
    std::vector<int> released;   // the conversations released, in order (the victim order)
    std::vector<int> taken_dev;  // the cards taken from, in order
    std::vector<std::pair<int, size_t>> given_back;   // [dev, bytes] the tail give-backs
    std::vector<std::string> log;

    void init() {
        free_bytes.assign((size_t) n_devs, 0);
        tail_releasable.assign((size_t) n_devs, 0);
        tail_surplus.assign((size_t) n_devs, 0);
        last_band.assign((size_t) n_devs, ~0ull);
        conv_held.assign((size_t) nseqs * (size_t) n_devs, 0);
        conv_idle.assign((size_t) nseqs, false);
        conv_idle_ms.assign((size_t) nseqs, 0.0);
        conv_used.assign((size_t) nseqs, 0);
    }
    size_t& held(int conv, int dev) { return conv_held[(size_t) conv * (size_t) n_devs + (size_t) dev]; }

    GovHooks hooks() {
        GovHooks h;
        h.pool_free = [this](int dev) { return (uint64_t) free_bytes[(size_t) dev]; };
        h.conv = [this](int conv) {
            ConvView v;
            v.idle = conv_idle[(size_t) conv];
            v.idle_ms = conv_idle_ms[(size_t) conv];
            v.used = conv_used[(size_t) conv];
            return v;
        };
        h.conv_held = [this](int conv, int dev) { return held(conv, dev); };
        h.release_conv = [this](int conv) {
            released.push_back(conv);
            size_t got = 0;
            for (int dev = 0; dev < n_devs; ++dev) {
                got += held(conv, dev);
                free_bytes[(size_t) dev] += held(conv, dev);   // (the granules back in the pool's free list)
                held(conv, dev) = 0;
            }
            return got;
        };
        h.expert_releasable = [this](int dev) { return tail_releasable[(size_t) dev]; };
        h.take_experts = [this](int dev, size_t want) {
            taken_dev.push_back(dev);
            const size_t got = std::min(want, tail_releasable[(size_t) dev]);
            tail_releasable[(size_t) dev] -= got;
            free_bytes[(size_t) dev] += got;   // (the tail's granules into the pool)
            return got;
        };
        h.pool_surplus = [this](int dev, size_t band) {
            last_band[(size_t) dev] = band;
            return tail_surplus[(size_t) dev];
        };
        h.give_back_tail = [this](int dev, size_t bytes) {
            given_back.emplace_back(dev, bytes);
            free_bytes[(size_t) dev] = free_bytes[(size_t) dev] > bytes ? free_bytes[(size_t) dev] - bytes : 0;
            return bytes;
        };
        return h;
    }
};

}  // namespace

int main() {
    {   // claims at admission (piece 4, MEM-6): the claim is booked - min(max_context, prompt +
        // min(max_new, answer_reserve 32768 for "ds4", the compiled table) - and the immediate
        // targets are grown through the broker; free bytes cover them: nothing is given
        Fake f;
        f.init();
        f.free_bytes[0] = 100000;
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, /*pool_cells*/ 1000000, /*bytes_per_cell*/ 1000);
        const GovDecision d = drv.admit(0, /*prompt*/ 100, /*max_new*/ 100, /*max_context*/ 1000000,
                                        {{0, 50000}});
        check(d == GovDecision::kBacked, "free bytes cover the prompt's backing: backed");
        check(f.released.empty(), "nothing was given way");
        check(drv.claims().admitted(0), "the claim is booked (MEM-6)");
        check(drv.claims().claim_of(0) == 200, "the claim is min(max_context, prompt + min(max_new, reserve)) = 200");
        // a re-admission replaces the claim and charges the difference, never a second copy
        drv.admit(0, 300, 100, 1000000, {{0, 1000}});
        check(drv.claims().claim_of(0) == 400, "a resume's claim replaces the first");
    }

    {   // the victim order is the compiled table's (MEM-7, D-002): rank 3 (idle past recent_s)
        // before rank 6 (a recent turn) whatever the costs, and a RUNNING conversation is never a
        // victim (MEM-5: its K/V outranks every evictable)
        Fake f;
        f.init();
        f.conv_idle = {false, true, true};            // conv 0 running, 1 idle old, 2 idle recent
        f.conv_idle_ms = {0.0, 200000.0, 5000.0};     // 200 s > recent_s (120 s, the compiled value)
        f.conv_used = {7, 3, 9};
        f.held(0, 0) = 1000;                          // the running one holds the most
        f.held(1, 0) = 100;                           // rank 3: the least
        f.held(2, 0) = 800;                           // rank 6: the most
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        const GovDecision d = drv.admit(0, 100, 100, 1000000, {{0, 500}});
        check(d == GovDecision::kBacked, "the table covered the 500");
        check(f.released.size() == 2 && f.released[0] == 1 && f.released[1] == 2,
              "rank 3 gave first (the oldest idle), then rank 6 - the table's order stands across ranks");
        // the release is the conversation's whole (the atomic unit is the conversation, not the
        // card): conv 1 gave its 100, conv 2 its 800 - the walk counted the shortfall's 500, the
        // rest stands free in the pool
        check(f.held(1, 0) == 0 && f.held(2, 0) == 0, "each asked conversation gave its whole");
        check(f.held(0, 0) == 1000, "the RUNNING conversation was never asked (MEM-5)");
        check(f.free_bytes[0] == 900, "the pool's free list carries what was given");
        // inside a rank, the longest-idle first (the cost's LRU order) - the admitting
        // conversation is a third, idle one holding nothing (F-A: it is never its own victim)
        Fake f2;
        f2.init();
        f2.conv_idle = {true, true, true};
        f2.conv_idle_ms = {130000.0, 500000.0, 1000.0};   // conv 0/1 past recent_s: both rank 3
        f2.conv_used = {1, 2, 3};
        f2.held(0, 0) = 300;
        f2.held(1, 0) = 300;
        BrokerDriver drv2(f2.hooks(), f2.n_devs, f2.nseqs, 1000000, 1000);
        drv2.admit(2, 10, 10, 1000000, {{0, 400}});
        check(f2.released.size() == 2 && f2.released[0] == 1 && f2.released[1] == 0,
              "inside the rank the longest-idle goes first (the cost's LRU order)");
    }

    {   // F-A: the admission walk never releases the ADMITTING conversation's own backing - the
        // default path's k != s at el_idle_victim, at the driver's seat.  `best` is chosen for its
        // reusable state (prefix reuse), so it is idle (seq_rid is set after the seat) and holds
        // bytes - and the longest-idle one is the CHEAPEST victim in its rank (cost is -idle_ms),
        // so without the guard its own admission would defeat the reuse that selected it.
        Fake f;
        f.init();
        f.conv_idle = {true, true, false};        // conv 0 idle old, conv 1 idle recent, conv 2 running
        f.conv_idle_ms = {500000.0, 100000.0, 0.0};   // 500 s > recent_s (120 s) -> rank 3; 100 s -> rank 6
        f.conv_used = {1, 2, 0};
        f.held(0, 0) = 400;                      // the admitting conversation's reusable backing
        f.held(1, 0) = 400;                      // the other idle victim
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, /*pool_cells*/ 1000, /*bytes_per_cell*/ 1000);
        const GovDecision d = drv.admit(0, 10, 10, 1000000, {{0, 400}});
        check(d == GovDecision::kBacked, "the shortfall was covered without the admitting conversation");
        check(f.released.size() == 1 && f.released[0] == 1,
              "the admitting conversation is never its own victim (F-A: the default path's k != s)");
        check(f.held(0, 0) == 400, "the reuse-chosen conversation's own prefix-reuse backing survived admit");
        // the guard scopes to the admission walk only: a later table walk may take it (no leak)
        drv.admit(1, 10, 10, 1000000, {});
        const GovDecision g = drv.grow(1, /*pos*/ 200, {{0, 800}});
        check(g == GovDecision::kBacked, "a later walk is covered");
        check(f.released.size() == 2 && f.released[1] == 0,
              "after admit the conversation is a victim again (the guard does not leak)");
    }

    {   // growth inside the claim never asks the broker (MEM-6: inside a claim, growth always
        // succeeds); kNeedsRoom goes to the table, and a granted growth books by book_grant (M1)
        Fake f;
        f.init();
        f.free_bytes[0] = 100000;
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, /*pool_cells*/ 1000, /*bytes_per_cell*/ 1000);
        drv.admit(0, 100, 100, 1000000, {{0, 50000}});   // claim 200; the pool's cells are few (1000)
        check(drv.claims().claim_of(0) == 200, "the claim stands at 200");
        // inside the claim: no broker call, no release, even with the free list empty
        f.free_bytes[0] = 0;
        const GovDecision inside = drv.grow(0, /*pos*/ 50, {{0, 999999}});
        check(inside == GovDecision::kBacked && f.released.empty(),
              "inside the claim growth always succeeds (MEM-6): the broker is not asked");
        // at the claim's edge with the pool's cells spent and no victim: kNeedsRoom -> the table
        // walk -> kWait (never a refusal, D-001/CTX-1); the claim does not move on a wait
        const GovDecision g = drv.grow(0, /*pos*/ 200, {{0, 50000}});
        check(g == GovDecision::kWait, "the table exhausted: kWait - never a refusal (D-001/CTX-1)");
        check(drv.claims().claim_of(0) == 200, "on a wait the claim does not move");
        // an idle victim stands: the walk gives, the growth is backed, the claim books (the claim
        // grows by the reserve, capped at max_context)
        f.conv_idle[1] = true;
        f.conv_idle_ms[1] = 200000.0;
        f.held(1, 0) = 60000;
        const GovDecision g2 = drv.grow(0, /*pos*/ 200, {{0, 50000}});
        check(g2 == GovDecision::kBacked, "the table covered the growth: backed");
        check(drv.claims().claim_of(0) == 200 + 32768, "the granted growth books by answer_reserve (M1)");
        check(f.released.size() == 1 && f.released[0] == 1, "the idle victim gave");
        // at max_context the answer ends `length` - the ONLY end (CTX-2)
        BrokerDriver drv2(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        drv2.admit(0, 100, 100, /*max_context*/ 200, {});
        check(drv2.claims().claim_of(0) == 200, "the claim never passes max_context");
        check(drv2.grow(0, 200, {{0, 1000}}) == GovDecision::kAtMaxContext,
              "at max_context: kAtMaxContext - the answer ends length (CTX-2, the only end)");
    }

    {   // the waits are waits (D-001/CTX-1): an in-flight vision loan holding what is missing is
        // wait_vision (MEM-5's one exception, D-031); nothing holding it is kWait
        Fake f;
        f.init();
        f.conv_idle = {false, false};
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        saguaro::mem::Loan vision;
        vision.lender = saguaro::mem::Owner::vision;
        vision.borrower = saguaro::mem::Owner::other;
        vision.where = Where::device;
        vision.dev = 0;
        vision.bytes = 4096;
        vision.reclaim = saguaro::mem::QuietPoint::encode_end;
        drv.broker().lend(vision);
        check(drv.admit(0, 100, 100, 1000000, {{0, 4096}}) == GovDecision::kWaitVision,
              "the in-flight loan holds what is missing: wait_vision");
        // the loan reclaimed: the ask is a plain wait now (the table is empty)
        drv.broker().note_quiet(saguaro::mem::QuietPoint::encode_end, Where::device, 0);
        check(drv.admit(0, 100, 100, 1000000, {{0, 4096}}) == GovDecision::kWait,
              "no loan holds it: kWait (the engine queues; SCHED-3)");
    }

    {   // the settle at a quiet point (piece 5): idle - the idle conversations' surplus past
        // keep_recent through Broker::settle (the oldest idle first, the table's order), the tail
        // surplus with the band 0 (the engine is idle), regrow after; not idle - no conversation
        // gives, the tail surplus with the compiled band (kSettleHysteresisBytes)
        Fake f;
        f.init();
        f.conv_idle = {true, true, true};
        f.conv_idle_ms = {200000.0, 5000.0, 500000.0};
        f.conv_used = {1, 2, 3};
        f.held(0, 0) = 100;
        f.held(1, 0) = 200;
        f.held(2, 0) = 300;
        f.tail_surplus[0] = 4000;
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        drv.set_keep_recent(2);
        std::vector<std::string> gives;
        drv.broker().set_log_sink([&](std::string_view line) { gives.emplace_back(line); });
        drv.settle(/*idle*/ true);
        // keep_recent 2: the most recently used (used 3, 2) keep - the engine's books name the SET
        // (surplus = the used-1 conversation's 100 bytes); the table names the ORDER (MEM-7: rank 3
        // before rank 6, the cost's LRU inside - conv 2 idle 500 s is the cheapest rank-3 cost), so
        // conv 2's give covers the surplus.  for_conv=none: the give-back is the slot's own.
        check(f.released.size() == 1 && f.released[0] == 2,
              "the idle surplus gives back through the table's order (rank 3, longest-idle first)");
        // the release is the conversation's whole (the atomic unit is the conversation, not the
        // card): conv 2 gave its 300, the walk counted the surplus's 100 - the rest stands free
        check(f.held(0, 0) == 100 && f.held(1, 0) == 200 && f.held(2, 0) == 0,
              "the asked conversation gave its whole; the kept conversations stand");
        check(gives.size() == 1 && gives[0] == "mem.give{from_owner=kv,bytes=100,for_conv=none,rank=3}",
              "the give-back runs through the table (Broker::settle), for_conv=none");
        check(f.last_band[0] == 0, "idle: the tail surplus is named with the band 0");
        check(f.given_back.size() == 1 && f.given_back[0].first == 0 && f.given_back[0].second == 4000,
              "the pool's surplus went back to the expert tail");
        // not idle: no conversation gives; the band is the compiled constant
        Fake f2;
        f2.init();
        f2.conv_idle = {true, true};
        f2.conv_idle_ms = {200000.0, 5000.0};
        f2.conv_used = {1, 2};
        f2.held(0, 0) = 100;
        f2.held(1, 0) = 200;
        f2.tail_surplus[0] = 3000;
        BrokerDriver drv2(f2.hooks(), f2.n_devs, f2.nseqs, 1000000, 1000);
        drv2.settle(/*idle*/ false);
        check(f2.released.empty(), "a request ending gives no conversation's backing back (the band stands)");
        check(f2.last_band[0] == saguaro::mem::kSettleHysteresisBytes,
              "the tail surplus is named with the compiled band (128 MB, D-027's shape)");
        check(f2.given_back.size() == 1 && f2.given_back[0].second == 3000, "the surplus went back");
        // the idle settle with nothing idle: nothing runs
        Fake f3;
        f3.init();
        f3.conv_idle = {false, false};
        BrokerDriver drv3(f3.hooks(), f3.n_devs, f3.nseqs, 1000000, 1000);
        drv3.settle(/*idle*/ true);
        check(f3.released.empty() && f3.given_back.empty(), "nothing idle, nothing given");
        // NIT-3: tied use clocks break by slot id ascending - the keep set (and so the surplus)
        // is reproducible: three never-used idle conversations with keep_recent 1 keep slot 0,
        // the surplus is slots 1+2's 500, and the table's walk gives in its own order
        Fake f4;
        f4.init();
        f4.conv_idle = {true, true, true};
        f4.conv_idle_ms = {200000.0, 200000.0, 200000.0};   // tied clocks AND tied costs (all rank 3)
        f4.conv_used = {0, 0, 0};
        f4.held(0, 0) = 100;
        f4.held(1, 0) = 200;
        f4.held(2, 0) = 300;
        BrokerDriver drv4(f4.hooks(), f4.n_devs, f4.nseqs, 1000000, 1000);
        drv4.set_keep_recent(1);
        drv4.settle(/*idle*/ true);
        check(f4.released.size() == 3 && f4.released[0] == 0 && f4.released[1] == 1 && f4.released[2] == 2,
              "tied clocks: slot 0 is kept (the tie-break), the walk gives the surplus's 500 in the table's order");
        check(f4.free_bytes[0] == 600, "the three whole releases carry the surplus's 500 (the rest stands free)");
    }

    {   // the expert tail as a victim (MEM-7 rank 7): the take funds a growth the conversations
        // cannot - and the take runs through the engine's own hook
        Fake f;
        f.init();
        f.conv_idle = {false, false};
        f.tail_releasable[0] = 2000;
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        const GovDecision d = drv.admit(0, 100, 100, 1000000, {{0, 1500}});
        check(d == GovDecision::kBacked, "the tail gave what the conversations could not");
        check(f.taken_dev.size() == 1 && f.taken_dev[0] == 0, "the take ran on the card");
        check(f.tail_releasable[0] == 500 && f.free_bytes[0] == 1500, "the tail's granules are in the pool");
    }

    {   // the growth queue (piece 10): a posted ask is answered by the driver's quiet_point
        Fake f;
        f.init();
        f.free_bytes[0] = 100000;
        BrokerDriver drv(f.hooks(), f.n_devs, f.nseqs, 1000000, 1000);
        auto req = std::make_shared<saguaro::mem::GrowRequest>();
        req->conv = 0;
        req->dev = 0;
        req->bytes = 500;
        check(drv.post_growth(req), "the ask is posted");
        check(drv.broker().growth_queued(), "the flag check sees it (ARCH 2.3)");
        check(drv.quiet_point() == 1, "the quiet point answers it");
        check(!drv.broker().growth_queued(), "the queue is empty again");
        check(req->answer.load() == static_cast<uint8_t>(saguaro::mem::GrowAnswer::granted),
              "the ask reads granted");
        check(drv.quiet_point() == 0, "an empty queue answers nothing");
    }

    std::printf("ds4_broker_test: %d checks OK\n", checks);
    return 0;
}