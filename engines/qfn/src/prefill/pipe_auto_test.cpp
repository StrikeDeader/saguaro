// pipe_auto_test: `--prefill-pipe auto`'s estimator (include/saguaro_qfn/prefill/pipe_auto.hpp) on synthetic stage-chunk
// timings shaped like real PCs, and the b/a chunk rule it feeds.  Pure, no GPU.
#include "saguaro_qfn/prefill/pipe_auto.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace pa = strata::prefill::pipe_auto;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

namespace {
struct Rig {
    const char* name;
    int stages;
    double b, a, e;    // per stage-chunk: ms, ms a token, ms a token per 1K of depth
    int64_t cap;       // the buffers' chunk (`prompt chunk auto`)
};

// the pipeline's time (ms) for an n-token prompt at depth `pos0` in chunks of c: each chunk's slowest stage once per
// chunk plus the fill / drain of the others - the model pipeline_chunk minimizes, here with the true b, a, e
double pipe_ms(const Rig& g, int64_t n, int64_t pos0, int64_t c) {
    double sum = 0, worst = 0;
    for (int64_t c0 = 0; c0 < n; c0 += c) {
        const double t = std::min(c, n - c0), d = (double) (pos0 + c0) / 1024.0 + t / 2048.0;
        const double s = g.b + g.a * t + g.e * t * d;
        sum += s;
        worst = std::max(worst, s);
    }
    return sum + (g.stages - 1) * worst;
}

// the chunks a `--prefill-pipe 1` run reads (before auto has settled): today's count, evened out on the 256 grid
std::vector<int64_t> even_chunks(int64_t n, int64_t cap) {
    const int64_t k = (n + cap - 1) / cap;
    const int64_t c = k <= 1 ? cap : std::min(cap, (((n + k - 1) / k) + 255) / 256 * 256);
    std::vector<int64_t> out;
    for (int64_t c0 = 0; c0 < n; c0 += c) out.push_back(std::min(c, n - c0));
    return out;
}

// feed `reads` prompt reads of the rig to `est` (agent-like: fresh prompts 600..24K, follow-ups at depth), `slow` of
// the stage-chunks slowed 1.3-2.5x (a decode beside them), the rest +-3 % noise; chunks via `chunker`
template <class Chunker>
void feed(pa::Estimator& est, const Rig& g, int reads, double slow, uint32_t seed, Chunker chunker) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> noise(0, 0.03);
    for (int r = 0; r < reads; ++r) {
        const int64_t n = 600 + (int64_t) (u(rng) * 23400);
        const int64_t pos0 = u(rng) < 0.5 ? 0 : (int64_t) (u(rng) * 60000);
        int64_t c0 = 0;
        for (int64_t c : chunker(n, pos0)) {
            for (int s = 0; s < g.stages; ++s) {
                const double d = (pos0 + c0 + 0.5 * c) / 1024.0;
                double ms = (g.b + g.a * c + g.e * c * d) * (1 + noise(rng));
                if (u(rng) < slow) ms *= 1.3 + 1.2 * u(rng);
                if (c >= 512) est.add(s, (double) c, d, ms);
            }
            c0 += c;
        }
        est.read_done();
    }
}

// does the estimate plan as well as the truth?  The true pipeline time of the chunks each picks, worst over prompts
double worst_loss(const Rig& g, const pa::Estimator& est) {
    double worst = 0;
    for (int64_t n : {2048, 4096, 6369, 8192, 12000, 17700, 32768}) {
        for (int64_t pos0 : {0, 40000}) {
            const double d = (pos0 + 0.5 * n) / 1024.0;
            const int64_t truth = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(g.b / (g.a + g.e * d)));
            const int64_t mine = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(est.ratio_at(d)));
            const double loss = pipe_ms(g, n, pos0, mine) / pipe_ms(g, n, pos0, truth) - 1;
            if (loss > 0.005)
                std::printf("pipe_auto_test:   %s: %lld tokens at %lld: %lld-token chunks, the truth's %lld (+%.2f %%: the "
                            "rule's 3 %% keep-today margin)\n", g.name, (long long) n, (long long) pos0, (long long) mine,
                            (long long) truth, 100 * loss);
            worst = std::max(worst, loss);
        }
    }
    return worst;
}
}  // namespace

int main() {
    char what[256];
    // the b/a rule (moved here from Prefill::pipeline_chunk): the chunks the live 4 x T4 logs show
    expect(pa::chunk_for_ratio(4860, 6144, 4, 1536) == 1792, "4 T4, b/a 1536: a 4860-token read in 1792-token chunks");
    expect(pa::chunk_for_ratio(4096, 6144, 4, 1536) == 2048, "4 T4, b/a 1536: 4096 in 2048");
    expect(pa::chunk_for_ratio(6369, 6144, 4, 1536) == 2304, "4 T4, b/a 1536: 6369 in 2304 (bench/qfn-pipe)");
    expect(pa::chunk_for_ratio(6369, 6144, 4, 6144) == 3328, "4 T4, b/a 6144: 6369 in 3328 (bench/qfn-pipe)");
    {
        const int64_t c = pa::chunk_for_ratio(8192, 8192, 2, 500);
        std::snprintf(what, sizeof what, "2 P40, b/a 500: an 8K read in ~2K chunks as issue #4 saw (got %lld)", (long long) c);
        expect(c >= 1792 && c <= 2048, what);
    }
    expect(pa::chunk_for_ratio(8192, 8192, 1, 500) == 8192, "one stage: nothing to pipeline");

    // the fit: exact data recovers b, a, e
    {
        std::vector<pa::Obs> o;
        for (double c : {512.0, 1024.0, 2048.0, 4096.0, 8192.0, 3000.0})
            for (double d : {1.0, 20.0}) o.push_back({c, d, 150 + 0.3 * c + 0.00135 * c * d});
        const pa::Fit f = pa::fit(o);
        std::snprintf(what, sizeof what, "exact data: b %.2f a %.4f e %.6f", f.b, f.a, f.e);
        expect(f.ok && std::fabs(f.b - 150) < 1 && std::fabs(f.a - 0.3) < 1e-3 && std::fabs(f.e - 0.00135) < 1e-4, what);
    }
    // sizes too alike: no fit (b and a cannot be told apart)
    {
        std::vector<pa::Obs> o;
        for (int i = 0; i < 20; ++i) o.push_back({2048.0 + (i % 3) * 64, 1.0, 150 + 0.3 * 2048});
        expect(!pa::fit(o).ok, "one chunk size: no estimate");
        pa::Estimator est;
        for (const pa::Obs& x : o) est.add(0, x.tokens, x.depth_k, x.ms);
        expect(!est.settled(), "one chunk size: the estimator does not settle (the seed stays)");
    }

    // rigs: issue #4's 2 x P40 (every expert in VRAM; ~150 ms gather a chunk, ~0.3 ms a token, the indexer's growth
    // from its 548K read), and two 4 x T4 shapes whose b/a is the live configs' (1536 Q4, 6144 Q8 - synthetic: the
    // live numbers came from a chunk sweep, not from per-chunk timings)
    // issue #4's measured sweep (2 x P40, Qwen4 Q8_0, every expert in VRAM; an ~8K read at each pipe through
    // strata_tune): the pipeline model k b + n a + (S - 1)(b + a C) fitted to the 1-chunk (678 tok/s) and 2-chunk
    // (883) reads gives b 147 ms (his timers: the gather ~150 ms a chunk) and a 0.719 ms a token a card - and then
    // predicts the other three within 4 %.  Its b/a is ~205: what auto would settle at on his box.
    {
        const double b = (12288.0 * 8192 / 678 * 1000 / 16384 - 8192.0 / 883 * 1000) / (12288.0 * 2 / 16384 - 3);
        const double a = (8192.0 / 678 * 1000 - 2 * b) / 16384;
        struct { int64_t c; double tok_s; } sweep[] = {{2048, 984}, {2304, 982}, {2816, 960}, {4096, 883}, {8192, 678}};
        const Rig p40{"2 x P40 (sweep fit)", 2, b, a, 0.0, 8192};
        double worst = 0;
        for (const auto& x : sweep) {
            const double pred = 8192.0 / pipe_ms(p40, 8192, 0, x.c) * 1000;
            worst = std::max(worst, std::fabs(pred / x.tok_s - 1));
            std::printf("pipe_auto_test: issue #4 sweep: %lld-token chunks measured %4.0f tok/s, the model %4.0f\n",
                        (long long) x.c, x.tok_s, pred);
        }
        std::snprintf(what, sizeof what, "issue #4: b %.0f ms a %.3f ms (b/a %.0f) reproduce his sweep within 4 %% (%.1f %%)",
                      b, a, b / a, 100 * worst);
        expect(b > 120 && b < 180 && worst < 0.04, what);
        // what the rule plans with that b/a for an 8K read, and how it compares with his best measured (984 tok/s)
        const int64_t c = pa::chunk_for_ratio(8192, 8192, 2, std::llround(b / a));
        const double pred = 8192.0 / pipe_ms(p40, 8192, 0, c) * 1000;
        std::printf("pipe_auto_test: issue #4: b/a %.0f plans an 8K read in %lld-token chunks, the model %.0f tok/s "
                    "(his best, --prefill-pipe 500: 984 measured)\n", b / a, (long long) c, pred);
        expect(c >= 1024 && c <= 2048, "issue #4: the measured b/a plans 1K-2K chunks for an 8K read");
    }

    const Rig rigs[] = {
        {"2 x P40 (issue #4)", 2, 150.0, 0.30, 0.00135, 8192},
        {"2 x P40 (sweep fit)", 2, 147.0, 0.719, 0.00135, 8192},
        {"4 x T4, Q4-like", 4, 96.0, 0.0625, 0.0004, 6144},
        {"4 x T4, Q8-like", 4, 400.0, 0.065, 0.0004, 6144},
    };
    for (const Rig& g : rigs) {
        pa::Estimator est;
        int reads = 0;
        while (!est.settled() && reads < 200) {
            feed(est, g, 1, 0.10, 1000 + reads, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            ++reads;
        }
        const double truth = g.b / g.a;
        std::snprintf(what, sizeof what, "%s: settles within 30 reads of pipe 1 (took %d)", g.name, reads);
        expect(est.settled() && reads <= 30, what);
        // more reads, now in the chunks the estimate plans (the engine's own loop)
        feed(est, g, 60, 0.10, 7, [&](int64_t n, int64_t pos0) {
            const int64_t c = pa::chunk_for_ratio(n, g.cap, g.stages,
                                                  std::llround(est.ratio_at((pos0 + 0.5 * n) / 1024.0)));
            std::vector<int64_t> out;
            for (int64_t c0 = 0; c0 < n; c0 += c) out.push_back(std::min(c, n - c0));
            return out;
        });
        double r0 = 0, eps = 0;
        est.combined(r0, eps);
        const double loss = worst_loss(g, est);
        std::printf("pipe_auto_test: %-20s true b/a %6.0f  fitted %6.0f (%+5.1f %%)  in force %6.0f  depth term %.4f "
                    "(true %.4f)  worst plan loss %.2f %%  (%lld chunks, %lld reads)\n",
                    g.name, truth, r0, 100 * (r0 / truth - 1), est.r0(), eps, g.e / g.a, 100 * loss,
                    (long long) est.observations(), (long long) est.reads());
        std::snprintf(what, sizeof what, "%s: fitted b/a %.0f within 15 %% of %.0f", g.name, r0, truth);
        expect(std::fabs(r0 / truth - 1) < 0.15, what);
        std::snprintf(what, sizeof what, "%s: b/a in force %.0f within 15 %% of %.0f", g.name, est.r0(), truth);
        expect(std::fabs(est.r0() / truth - 1) < 0.15, what);
        // (pipeline_chunk keeps today's chunks unless a plan is 3 % better: an estimate a hair off near that edge
        //  may keep them where the truth would not, which costs up to that margin, no more)
        std::snprintf(what, sizeof what, "%s: the planned chunks cost at most 4 %% over the truth's (%.2f %%)", g.name,
                      100 * loss);
        expect(loss < 0.04, what);
    }

    // a saved value: in force at once, then the EWMA walks it to this PC's (saved 1536 on a P40 pair: ~500)
    {
        const Rig& g = rigs[0];
        pa::Estimator est;
        est.load(1536, 0);
        expect(est.settled() && std::fabs(est.r0() - 1536) < 1e-9, "a saved value is in force from the start");
        int moves = 0, reads = 0;
        double last = est.r0();
        for (; reads < 60 && std::fabs(est.r0() / 500 - 1) > 0.2; ++reads) {
            feed(est, g, 1, 0.05, 50 + reads, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            if (est.r0() != last) { ++moves; last = est.r0(); }
        }
        std::snprintf(what, sizeof what, "saved 1536 on a P40 pair: within 20 %% of 500 after %d reads, %d moves (now %.0f)",
                      reads, moves, est.r0());
        expect(std::fabs(est.r0() / 500 - 1) <= 0.2 && reads <= 40, what);
        std::printf("pipe_auto_test: saved 1536 -> %.0f after %d reads in %d moves of the value in force\n", est.r0(),
                    reads, moves);
        // steady state (converged): the value in force holds still on noise - a prompt's chunks do not wobble
        feed(est, g, 40, 0.10, 600, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
        double held = est.r0();
        int moved = 0;
        for (int i = 0; i < 60; ++i) {
            feed(est, g, 1, 0.10, 900 + i, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            if (est.r0() != held) { ++moved; held = est.r0(); }
        }
        std::snprintf(what, sizeof what, "steady state: the value in force moved %d times in 60 reads (now %.0f)", moved,
                      est.r0());
        expect(moved <= 1 && std::fabs(est.r0() / 500 - 1) < 0.15, what);
    }
    // heavy interference: 30 % of the chunks slowed by a decode beside them
    {
        const Rig& g = rigs[0];
        pa::Estimator est;
        feed(est, g, 80, 0.30, 4242, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
        std::snprintf(what, sizeof what, "30 %% of chunks slowed: b/a %.0f within 20 %% of 500", est.r0());
        expect(est.settled() && std::fabs(est.r0() / 500 - 1) < 0.2, what);
    }

    // issue #27: a saved value is checked against this run's first fit; more than 2x off it goes at once
    {
        const Rig& g = rigs[0];   // true b/a 500
        pa::Estimator est;
        est.load(92, 0);
        expect(est.from_saved(), "a loaded value is unchecked until the first fit");
        bool replaced = false;
        double saved = 0;
        int reads = 0;
        for (; reads < 30 && !replaced; ++reads) {
            std::mt19937 rng(77 + reads);
            for (int64_t c : even_chunks(600 + (int64_t) (rng() % 23400), g.cap))
                for (int s = 0; s < g.stages; ++s) {
                    if (c < 512) continue;
                    const pa::Estimator::Event ev = est.add(s, (double) c, 1.0, g.b + g.a * c + g.e * c);
                    if (ev.replaced) { replaced = true; saved = ev.saved; }
                }
            est.read_done();
        }
        std::snprintf(what, sizeof what, "saved 92, truth 500: replaced at once by the first fit (after %d reads, now %.0f)",
                      reads, est.r0());
        expect(replaced && std::fabs(saved - 92) < 1e-9 && std::fabs(est.r0() / 500 - 1) < 0.15 && !est.from_saved(), what);
    }
    {   // within 2x: kept, then walked by the EWMA as before (no jump)
        const Rig& g = rigs[0];
        pa::Estimator est;
        est.load(700, 0);
        bool replaced = false;
        for (int reads = 0; reads < 30 && est.from_saved(); ++reads)
            feed(est, g, 1, 0.0, 300 + reads, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
        // (feed hides the events: a replace would have set r0 to the fit, a value 700 is more than 15 % off)
        replaced = std::fabs(est.r0() - 700) > 1e-9 && std::fabs(est.r0() / 500 - 1) < 0.05;
        std::snprintf(what, sizeof what, "saved 700, truth 500: not replaced at once (checked: %d, in force %.0f)",
                      (int) !est.from_saved(), est.r0());
        expect(!est.from_saved() && !replaced && est.r0() > 500, what);
    }
    {   // the saved value is not used until the fit exists: no fit (one chunk size) keeps it, unchecked
        pa::Estimator est;
        est.load(92, 0);
        for (int i = 0; i < 40; ++i) est.add(i % 2, 1024.0, 1.0, 150 + 0.3 * 1024);
        expect(est.from_saved() && std::fabs(est.r0() - 92) < 1e-9, "one chunk size: the saved value stays, unchecked");
    }

    // issue #27's follow-up: repeated same-size reads under a planted 92 (true ~900).  The plan's chunks never vary
    // on their own - the fit needs sizes kMinSpread apart - so the exploring read (one eligible read in five while
    // the value is unchecked) must reach a fit and replace the saved value within a few reads; nothing explores once
    // the value is checked.  (plan_chunk's loop: the plan in force's chunks, then explore()'s verdict, then the
    // exploring size - exactly what Prefill::plan_chunk does per read.)
    {
        const Rig g{"explore rig", 2, 150.0, 1.0 / 6.0, 0.0004, 6144};   // true b/a 900
        pa::Estimator est;
        est.load(92, 0);
        int reads = 0, explored = 0;
        bool replaced = false;
        double saved = 0;
        for (; reads < 30 && !replaced; ++reads) {
            const int64_t n = 12000;   // the same size every read: the workload that locked in
            const int64_t c0 = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(est.r0()));
            int64_t c = c0;
            if (est.explore((n + c0 - 1) / c0)) { c = pa::explore_chunk(c0, g.cap); ++explored; }
            for (int64_t x = 0; x < n; x += c) {
                const int64_t t = std::min(c, n - x);
                if (t < 512) continue;   // (a stage records no chunk smaller than 512)
                for (int s = 0; s < g.stages; ++s) {
                    const double d = (x + 0.5 * t) / 1024.0;
                    const pa::Estimator::Event ev = est.add(s, (double) t, d, g.b + g.a * t + g.e * t * d);
                    if (ev.replaced) { replaced = true; saved = ev.saved; }
                }
            }
            est.read_done();
        }
        std::snprintf(what, sizeof what,
                      "planted 92, true 900, same-size reads: replaced at once by the first fit (after %d reads, %d of "
                      "them exploring, now %.0f)", reads, explored, est.r0());
        expect(replaced && std::fabs(saved - 92) < 1e-9 && !est.from_saved() && std::fabs(est.r0() / 900 - 1) < 0.15 &&
                   reads <= 5 && explored >= 1, what);
        std::printf("pipe_auto_test: explore: planted 92 replaced by the first fit after %d reads (%d exploring), "
                    "in force %.0f\n", reads, explored, est.r0());
        expect(!est.explore(12) && !est.explore(1000), "nothing explores once the value is checked");
    }
    {   // a fresh run on the same workload (no saved value): the seed's chunks never vary either; the exploring read
        // must settle it within a few reads too, and exploring stops at settling
        const Rig g{"explore fresh", 2, 150.0, 1.0 / 6.0, 0.0004, 6144};
        pa::Estimator est;
        int reads = 0, explored = 0;
        for (; reads < 30 && !est.settled(); ++reads) {
            const int64_t n = 24000;   // the seed plans 4 chunks for it (>= kExploreMinChunks)
            const int64_t c0 = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(est.r0()));
            int64_t c = c0;
            if (est.explore((n + c0 - 1) / c0)) { c = pa::explore_chunk(c0, g.cap); ++explored; }
            for (int64_t x = 0; x < n; x += c) {
                const int64_t t = std::min(c, n - x);
                if (t < 512) continue;
                for (int s = 0; s < g.stages; ++s) {
                    const double d = (x + 0.5 * t) / 1024.0;
                    est.add(s, (double) t, d, g.b + g.a * t + g.e * t * d);
                }
            }
            est.read_done();
        }
        double r0 = 0, eps = 0;
        est.combined(r0, eps);
        std::snprintf(what, sizeof what, "fresh run, same-size reads: settled after %d reads (%d exploring), fitted "
                      "b/a %.0f", reads, explored, r0);
        expect(est.settled() && reads <= 5 && explored >= 1 && std::fabs(r0 / 900 - 1) < 0.15 && !est.explore(12),
               what);
    }
    {   // the exploring size: at least kMinSpread away from the plan's, downward where there is room, never below
        // the 512 a stage records, at most the buffers' chunk
        expect(pa::explore_chunk(1024, 6144) == 512 && pa::explore_chunk(1536, 6144) == 768 &&
                   pa::explore_chunk(2048, 6144) == 1024 && pa::explore_chunk(6144, 6144) == 3072 &&
                   pa::explore_chunk(768, 6144) == 512,
               "the exploring chunk is half the plan's on the 256 grid, clamped to >= 512");
        expect(1024.0 >= pa::kMinSpread * 512 && 768.0 >= pa::kMinSpread * 512 && 640.0 >= pa::kMinSpread * 512,
               "512 is >= kMinSpread away from 1024, 768 and 640");
        expect(pa::explore_chunk(512, 6144) == 1024 && pa::explore_chunk(512, 768) == 768,
               "with no room down (512 < 640) it doubles, at most the buffers' chunk");
    }

    // prefill-pipe.txt rows: the key covers the state; an old-format row loads as unknown age
    {
        const std::string layout = "/m/pack-ud-q4_k_xl split 22 on 0,1";
        const std::string st = "parallel 2, resident budget 8.00 GiB, expert blob 1234 B, build abc, experts in VRAM all";
        const std::string st2 = "parallel 1, resident budget 8.00 GiB, expert blob 1234 B, build abc, experts in VRAM all";
        const std::string mine = pa::format_row(layout, st, 830.6, 0.0037, 392, 59, "2026-12-10", "abc");
        const std::string other = pa::format_row(layout, st2, 92.1, 0, 51, 6, "2026-12-01", "abc");
        const std::string old = layout + "\t92.1\t0\t51\t14\n";
        const std::string elsewhere = "/m/pack-ud-q4_k_xl split 10 on 0,1,2,3\t1500\t0\t80\t9\n";
        pa::Row r = pa::parse_row(mine);
        expect(r.ok && !r.old_format && r.key == pa::row_key(layout, st) && std::fabs(r.r0 - 830.6) < 1e-9 &&
                   r.reads == 59 && r.chunks == 392 && r.date == "2026-12-10" && r.build == "abc",
               "a new row round-trips");
        r = pa::parse_row(old);
        expect(r.ok && r.old_format && r.key == layout && std::fabs(r.r0 - 92.1) < 1e-9 && r.reads == 14,
               "an old-format row parses");
        expect(!pa::parse_row("# comment\n").ok && !pa::parse_row("x\ty\n").ok && !pa::parse_row(layout + "\t0.5\t0\t1\t1\n").ok,
               "comments, short rows and b/a <= 1 are not rows");
        int n_other = -1;
        r = pa::find_row({other, old, mine, elsewhere}, layout, st, &n_other);
        expect(r.ok && !r.old_format && std::fabs(r.r0 - 830.6) < 1e-9 && n_other == 1, "this setup's own row wins");
        r = pa::find_row({other, elsewhere}, layout, st, &n_other);
        expect(!r.ok && n_other == 1, "a row saved under another state is not used");
        r = pa::find_row({elsewhere}, layout, st, &n_other);
        expect(!r.ok && n_other == 0, "another layout's row is not used");
        r = pa::find_row({other, old}, layout, st);
        expect(r.ok && r.old_format && std::fabs(r.r0 - 92.1) < 1e-9, "no own row: the old-format row of the layout loads");
        expect(pa::describe(pa::parse_row(old)) == "b/a 92 from an old-format row (unknown age, build and setup)",
               "an old row is described as unknown age");
        expect(pa::describe(pa::parse_row(pa::format_row(layout, st, 92.1, 0, 51, 6, "2026-12-10", "1.3.7"))) ==
                   "b/a 92 measured 2026-12-10 by build 1.3.7 from 6 reads",
               "a new row says when, by which build, from how many reads");
        // saving this setup's row drops its old row and the old-format row of the layout, keeps the rest
        expect(!pa::keep_line(mine, layout, st) && !pa::keep_line(old, layout, st) && pa::keep_line(other, layout, st) &&
                   pa::keep_line(elsewhere, layout, st) && !pa::keep_line("# header\n", layout, st),
               "a save replaces its own and the layout's old-format row only");
    }

    if (g_fail) { std::fprintf(stderr, "pipe_auto_test: %d failure(s)\n", g_fail); return 1; }
    std::printf("pipe_auto_test: OK\n");
    return 0;
}
