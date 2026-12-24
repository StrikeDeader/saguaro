// tests/glm_live_pf_test.cpp - the SAGUARO_GLM_IDLE_PREFETCH pass's two rules (include/saguaro/core/glm_live_pf.hpp):
// the link's credit bucket and the idle pass's free-slot hands, each against the cases it was written for.
// CPU only, no model, no CUDA.
#include "saguaro/core/glm_live_pf.hpp"

#include <cstdio>

namespace m = maya::core;

static int fails = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++fails;                                                   \
        }                                                              \
    } while (0)

static m::LivePfCand cand(uint32_t lv, int il, int e, int rs) { return m::LivePfCand{lv, il, e, rs}; }

int main() {
    {   // the bucket: dt spends the wait, rate fills it, burst caps it, dt 0 keeps it, kick only ever lifts it
        CHECK(m::live_pf_credit(0.0, 1.0, 275.0, 32.0) == 32.0);        // one full second: capped at the burst
        CHECK(m::live_pf_credit(0.0, 0.01, 275.0, 32.0) > 2.7);         // 10 ms of a 275/s link
        CHECK(m::live_pf_credit(0.0, 0.01, 275.0, 32.0) < 2.9);
        CHECK(m::live_pf_credit(4.0, 0.0, 275.0, 32.0) == 4.0);         // (two calls at one instant: one bucket)
        CHECK(m::live_pf_credit(31.0, 0.01, 275.0, 32.0) == 32.0);      // (the fill stops at the burst, never past)
        CHECK(m::live_pf_credit(10.0, 1.0, 0.0, 32.0) == 10.0);         // rate 0: nothing grows
        CHECK(m::live_pf_credit(0.0, 0.1, 275.0, 0.0) > 27.0);          // burst 0: no cap
        CHECK(m::live_pf_credit(3.0, 0.0, 0.0, 32.0, 64.0) == 64.0);    // (the kick lifts a dry bucket)
        CHECK(m::live_pf_credit(100.0, 0.0, 0.0, 32.0, 64.0) == 64.0);  // (the burst caps the bucket first, the kick
                                                                         //  lifts it again: a kick never takes below)
        CHECK(m::live_pf_credit(5.0, 0.0, 0.0, 32.0, -1.0) == 5.0);     // (kick <= 0: no-op)
    }
    {   // nothing to hand: no candidates, no hands allowed, a layer with no free slot, a level-0 pair
        std::vector<m::LivePfHand> out;
        m::live_pf_plan({}, {{0}, {1}}, 8, 2, out);
        CHECK(out.empty());
        std::vector<m::LivePfCand> cs = {cand(10, 0, 3, 7)};
        m::live_pf_plan(cs, {{}, {0}}, 8, 2, out);   // (layer 0 has no free slot: layer 0's pair waits)
        CHECK(out.empty());
        m::live_pf_plan(cs, {{0}, {1}}, 0, 2, out);
        CHECK(out.empty());
        m::live_pf_plan(cs, {{0}, {1}}, -3, 2, out);
        CHECK(out.empty());
        std::vector<m::LivePfCand> z = {cand(0, 0, 3, 7)};
        m::live_pf_plan(z, {{0}}, 8, 2, out);
        CHECK(out.empty());
        std::vector<m::LivePfCand> bad = {cand(9, -1, 0, 0), cand(9, 2, 0, 0)};   // (no such layers here)
        m::live_pf_plan(bad, {{0}}, 8, 2, out);
        CHECK(out.empty());
    }
    {   // one hand: the slot from the layer's free list, the RAM slot and the level carried through
        std::vector<m::LivePfHand> out;
        std::vector<m::LivePfCand> cs = {cand(40, 1, 9, 5)};
        m::live_pf_plan(cs, {{11}, {21, 22, 23}}, 8, 2, out);
        CHECK(out.size() == 1 && out[0].il == 1 && out[0].e == 9 && out[0].slot == 21 && out[0].rs == 5 &&
              out[0].lv == 40);
    }
    {   // the order: level down first whatever the input order, then layer, then expert - and repeatable
        std::vector<m::LivePfHand> out;
        std::vector<m::LivePfCand> cs = {cand(5, 0, 0, 0), cand(65, 2, 1, 1), cand(9, 0, 4, 2),
                                         cand(9, 0, 2, 3), cand(9, 1, 1, 4), cand(40, 0, 8, 5)};
        for (int rep = 0; rep < 3; ++rep) {
            m::live_pf_plan(cs, {{10, 11, 12, 13}, {20}, {30}}, 8, 0, out);
            CHECK(out.size() == 6);
            CHECK(out[0].e == 1 && out[0].il == 2);   // (the floor, 65)
            CHECK(out[1].lv == 40 && out[1].e == 8);
            CHECK(out[2].lv == 9 && out[2].il == 0 && out[2].e == 2);   // (ties: layer, then expert)
            CHECK(out[3].lv == 9 && out[3].il == 0 && out[3].e == 4);
            CHECK(out[4].lv == 9 && out[4].il == 1);
            CHECK(out[5].lv == 5);
        }
    }
    {   // the caps: max_hands takes the first hands of that order; max_a_layer lets a cold layer in behind a hot one
        std::vector<m::LivePfHand> out;
        std::vector<m::LivePfCand> cs = {cand(50, 0, 0, 0), cand(40, 0, 1, 1), cand(30, 0, 2, 2),
                                         cand(20, 1, 3, 3), cand(10, 2, 4, 4)};
        m::live_pf_plan(cs, {{0, 1}, {0}, {0}}, 2, 0, out);
        CHECK(out.size() == 2 && out[0].e == 0 && out[1].e == 1);
        m::live_pf_plan(cs, {{0, 1, 2}, {0}, {0}}, 8, 2, out);
        CHECK(out.size() == 4);
        CHECK(out[0].e == 0 && out[1].e == 1);           // (layer 0 takes its cap of two and closes for the pass)
        CHECK(out[2].lv == 20 && out[2].il == 1);        // (the 30 is over layer 0's cap: the 20's layer takes it)
        CHECK(out[3].lv == 10 && out[3].il == 2);
        // a hot layer over its cap does NOT starve the lower ones: with cap 1 only the 50 goes for layer 0, and the
        // 20 / 10 layers still get their slots this pass
        m::live_pf_plan(cs, {{0, 1, 2}, {0}, {0}}, 8, 1, out);
        CHECK(out.size() == 3 && out[0].e == 0 && out[1].il == 1 && out[2].il == 2);
    }
    {   // one slot, one hand: a layer's free list feeds its best candidates in list order, and runs out
        std::vector<m::LivePfHand> out;
        std::vector<m::LivePfCand> cs = {cand(30, 0, 1, 4), cand(20, 0, 2, 5), cand(10, 0, 3, 6)};
        m::live_pf_plan(cs, {{7, 8}}, 8, 0, out);
        CHECK(out.size() == 2);
        CHECK(out[0].e == 1 && out[0].slot == 7 && out[0].rs == 4);
        CHECK(out[1].e == 2 && out[1].slot == 8 && out[1].rs == 5);
    }
    {   // out is replaced, not appended to
        std::vector<m::LivePfHand> out = {{9, 9, 9, 9, 9}};
        m::live_pf_plan({}, {{0}}, 8, 2, out);
        CHECK(out.empty());
    }
    std::printf("glm_live_pf_test: %s\n", fails == 0 ? "OK" : "FAILED");
    return fails == 0 ? 0 : 1;
}
