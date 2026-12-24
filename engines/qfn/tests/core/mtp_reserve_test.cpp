// tests/core/mtp_reserve_test.cpp - the reserve of a start with the MTP drafter and the ladder that lowers slots, chunk
// and the drafter (include/saguaro_qfn/core/mtp_reserve.hpp).  No GPU.
#include "saguaro_qfn/core/mtp_reserve.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace strata::core;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    // the drafter's scratch + KV as the engine printed it ("MTP: ... scratch + KV N MiB"), RTX 4090, Compact
    struct Row { int chunk; long long ctx; double mib; };
    const Row rows[] = {{256, 8192, 140}, {1024, 8192, 472}, {256, 131072, 309}, {1024, 131072, 641}, {256, 524288, 849}, {1024, 524288, 1181}};
    for (const Row& r : rows) CHECK(std::abs(mtp_arena_mib(r.chunk, r.ctx) - r.mib) <= 3.0);

    // never below the old fixed 1000 MiB
    CHECK(mtp_reserve_mib(16, 4096) >= 1000);
    CHECK(mtp_reserve_mib(256, 8192) >= 1000);
    // the measured cards: more than the least reserve that ran (a start that failed at the old reserve now gets enough)
    CHECK(mtp_reserve_mib(1024, 131072) >= 1350 + 150);   // RTX 4090 Balanced, 1350 MiB was the least that ran
    CHECK(mtp_reserve_mib(768, 131072) >= 1175 + 100);
    CHECK(mtp_reserve_mib(512, 131072) >= 1200);           // RTX 4060 Ti 16 GB Balanced / Ultra: 1000 fails, 1150 runs
    CHECK(mtp_reserve_mib(256, 131072) >= 1150);           // RTX 3060 12 GB Balanced: 1000 fails, 1150 runs
    // grows with the chunk, the context and the slots
    CHECK(mtp_reserve_mib(512, 131072) > mtp_reserve_mib(256, 131072));
    CHECK(mtp_reserve_mib(1024, 131072) > mtp_reserve_mib(512, 131072));
    CHECK(mtp_reserve_mib(256, 524288) > mtp_reserve_mib(256, 131072));
    CHECK(mtp_reserve_mib(256, 1048576) > mtp_reserve_mib(256, 524288));
    CHECK(mtp_reserve_mib(256, 131072, 4) >= mtp_reserve_mib(256, 131072, 1));
    CHECK(mtp_reserve_mib(4096, 131072) < 4000);
    CHECK(mtp_reserve_mib(0, 0) >= 1000);

    // the ladder.  free / model sizes in MiB
    const uint64_t kUltra = 26778, kBalanced = 21586, kCompact = 10958;
    {   // RTX 5090 32 GB, Compact: everything stays
        const MtpPlan p = mtp_plan(31000, kCompact, 1024, false, 131072, 14, 1000);
        CHECK(p.chunk == 1024 && p.slots == 14 && !p.drop_mtp && p.reserve_mib == mtp_reserve_mib(1024, 131072, 14));
    }
    {   // RTX 5090 32 GB, Ultra --parallel 3: decodes slower with a bigger chunk, so 256; one slot and the other tiers keep 1024
        const MtpPlan p = mtp_plan(31000, kUltra, 1024, false, 131072, 3, 1000, true);
        CHECK(p.chunk == 256 && p.slots == 3 && !p.drop_mtp);
        const MtpPlan q = mtp_plan(31000, kUltra, 1024, false, 131072, 1, 1000, true);
        CHECK(q.chunk == 1024);
        const MtpPlan r = mtp_plan(31000, kBalanced, 1024, false, 131072, 7, 1000, false);
        CHECK(r.chunk == 1024 && r.slots == 7);
        const MtpPlan s = mtp_plan(31000, kUltra, 1024, true, 131072, 3, 1000, true);   // explicit chunk wins
        CHECK(s.chunk == 1024);
    }
    {   // RTX 4090 24 GB, Ultra: the model does not fit, the default chunk goes to 256
        const MtpPlan p = mtp_plan(23599, kUltra, 1024, false, 131072, 1, 1000);
        CHECK(p.chunk == 256 && p.slots == 1 && !p.drop_mtp && p.reserve_mib == mtp_reserve_mib(256, 131072, 1));
        CHECK(p.notes.size() == 2);
    }
    {   // RTX 4090 24 GB, Balanced: fits with room, keeps 1024
        const MtpPlan p = mtp_plan(23599, kBalanced, 1024, false, 131072, 2, 1000);
        CHECK(p.chunk == 1024 && p.slots == 2 && p.reserve_mib == mtp_reserve_mib(1024, 131072, 2));
    }
    {   // an explicit chunk wins while the card holds it
        const MtpPlan p = mtp_plan(23599, kUltra, 1024, true, 131072, 1, 1000);
        CHECK(p.chunk == 1024 && !p.drop_mtp);
    }
    {   // a larger --vram-reserve of the person wins
        const MtpPlan p = mtp_plan(23599, kBalanced, 256, false, 131072, 1, 3000);
        CHECK(p.reserve_mib == 3000);
    }
    {   // a small card: slots first, then the chunk, then the drafter
        const MtpPlan a = mtp_plan(6000, kCompact, 256, false, 131072, 9, 1000);
        CHECK(!a.drop_mtp && a.slots < 9 && a.slots >= 1);
        const MtpPlan b = mtp_plan(4000, kCompact, 1024, true, 131072, 1, 1000);   // explicit chunk: not touched, the drafter goes
        CHECK(b.drop_mtp && b.chunk == 1024);
        const MtpPlan c = mtp_plan(2500, kCompact, 256, false, 131072, 3, 1000);
        CHECK(c.drop_mtp);
        const MtpPlan d = mtp_plan(5200, kCompact, 1024, false, 131072, 1, 1000);   // chunk comes down before the drafter
        CHECK(!d.drop_mtp && d.chunk < 1024);
    }
    if (g_bad == 0) std::printf("mtp_reserve_test: ok (1024/128K %llu MiB, 512/128K %llu, 256/128K %llu, 256/8K %llu)\n", static_cast<unsigned long long>(mtp_reserve_mib(1024, 131072)),
                                static_cast<unsigned long long>(mtp_reserve_mib(512, 131072)), static_cast<unsigned long long>(mtp_reserve_mib(256, 131072)),
                                static_cast<unsigned long long>(mtp_reserve_mib(256, 8192)));
    return g_bad == 0 ? 0 : 1;
}