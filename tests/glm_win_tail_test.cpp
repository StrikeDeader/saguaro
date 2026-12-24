// The fused win_cpu_merged tail (SAGUARO_GLM_WIN_FUSE_COMBINE, on): the window's per-token weighted combine and
// sequence publish run as tail jobs of the x3_jobs batch instead of a post-barrier loop - each token's tail waits on
// a cache-line-padded per-token completion counter, decremented when one of the token's experts finishes its last
// band (the expert's padded c_out reaching its band count fires its on_exp_done once, which decrements every token
// that routed it).  Threads and fake jobs: the band jobs write the experts' down rows (poisoned before the run, so a
// tail that combined a row before its last band wrote it shows up), the counters, waits and combine are as in
// glm_fast_path.cu's x3_jobs_tail / win_cpu_merged, and the combined answers must be bit for bit the post-barrier
// loop's (the same summation, i order, per row).  Host only, no GPU.
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr int kWinMax = 8;     // the window's tokens
constexpr int n_embd = 64;     // the fake experts' rows
constexpr float kPoison = -12345.0f;

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

void relax() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// the fake expert e's down row element r (the band job's value; the reference sums the same numbers)
float dn_value(int e, int r) { return (float) (e * 4096 + r) * 0.25f + 0.125f * (float) ((r % 7) - 3); }

struct alignas(64) PadAtomic {
    std::atomic<int> v;
};

// a run of njobs jobs over `threads` takers (the caller and the workers), claimed in turn as the pools do
template <class F>
void run_jobs(int njobs, int threads, const F& f) {
    std::atomic<int> next{0}, done{0};
    std::vector<std::thread> th;
    for (int t = 1; t < threads; ++t)
        th.emplace_back([&] {
            for (;;) {
                const int job = next.fetch_add(1, std::memory_order_relaxed);
                if (job >= njobs) break;
                f(job);
                done.fetch_add(1, std::memory_order_release);
            }
        });
    int ran = 0;
    for (;;) {
        const int job = next.fetch_add(1, std::memory_order_relaxed);
        if (job >= njobs) break;
        f(job);
        ++ran;
    }
    if (ran > 0) done.fetch_add(ran, std::memory_order_release);
    while (done.load(std::memory_order_acquire) < njobs) relax();
    for (auto& t : th) t.join();
}

// one window: nb tokens, each routing ne[j] of the n_exp fake experts (several tokens may route the same expert, as
// a merged window's do), DB bands to an expert's row, over `threads` takers
bool one_window(int nb, const int* ne, const int ent[kWinMax][8], const float w[kWinMax][8], int n_exp, int DB,
                int threads) {
    // the tokens each expert serves (the merged window's on_exp_done decrements every one of them)
    std::vector<std::vector<int>> serves(n_exp);
    for (int j = 0; j < nb; ++j)
        for (int i = 0; i < ne[j]; ++i) serves[ent[j][i]].push_back(j);

    std::vector<float> dn((size_t) n_exp * n_embd, kPoison);
    std::vector<float> out((size_t) nb * n_embd, kPoison);
    std::vector<int> seq(nb, 0);
    std::vector<int> fired(n_exp, 0);
    PadAtomic tok_rem[kWinMax];
    for (int j = 0; j < nb; ++j) tok_rem[j].v.store(ne[j], std::memory_order_relaxed);
    std::vector<PadAtomic> c_out(n_exp);
    for (int e = 0; e < n_exp; ++e) c_out[e].v.store(0, std::memory_order_relaxed);

    const int ob = n_exp * DB;   // the band jobs, then the nb tail jobs
    run_jobs(ob + nb, threads, [&](int job) {
        if (job < ob) {
            const int e = job / DB, b = job % DB;
            const int bw = n_embd / DB;
            for (int r = b * bw; r < (b + 1) * bw; ++r) dn[(size_t) e * n_embd + r] = dn_value(e, r);
            // the expert's last band fires its on_exp_done, once (c_out as x3_jobs_tail's)
            if (c_out[e].v.fetch_add(1, std::memory_order_acq_rel) + 1 == DB) {
                ++fired[e];
                for (int j : serves[e]) tok_rem[j].v.fetch_sub(1, std::memory_order_release);
            }
        } else {
            const int j = job - ob;
            // the token's tail: wait for every one of its experts' last bands, then combine in i order
            while (tok_rem[j].v.load(std::memory_order_acquire) > 0) relax();
            float* o = out.data() + (size_t) j * n_embd;
            for (int r = 0; r < n_embd; ++r) {
                float m = 0.0f;
                for (int i = 0; i < ne[j]; ++i) m += w[j][i] * dn[(size_t) ent[j][i] * n_embd + r];
                o[r] = m;
            }
            std::atomic_thread_fence(std::memory_order_release);
            seq[j] = j + 1;
        }
    });
    for (int e = 0; e < n_exp; ++e)
        if (fired[e] != 1) {
            std::fprintf(stderr, "FAIL: expert %d fired %d times (want 1)\n", e, fired[e]);
            ++fails;
            return false;
        }
    // the post-barrier loop's answer: the same summation over the finished rows, bit for bit
    for (int j = 0; j < nb; ++j) {
        const float* o = out.data() + (size_t) j * n_embd;
        for (int r = 0; r < n_embd; ++r) {
            float m = 0.0f;
            for (int i = 0; i < ne[j]; ++i) m += w[j][i] * dn[(size_t) ent[j][i] * n_embd + r];
            if (std::memcmp(&m, &o[r], sizeof m) != 0) {
                std::fprintf(stderr, "FAIL: token %d element %d: tail %.9g, loop %.9g\n", j, r, (double) o[r],
                             (double) m);
                ++fails;
                return false;
            }
        }
        if (seq[j] != j + 1) {
            std::fprintf(stderr, "FAIL: token %d's sequence not published\n", j);
            ++fails;
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(1441);
    for (int iter = 0; iter < 300 && fails == 0; ++iter) {
        const int nb = 2 + (int) (rng() % (kWinMax - 1));   // the fused path's >= 2 tokens
        const int n_exp = 2 + (int) (rng() % 12);
        const int DB = 1 << (int) (rng() % 4);              // 1, 2, 4 or 8 bands (n_embd / DB whole)
        const int threads = 1 + (int) (rng() % 8);
        int ne[kWinMax] = {};
        int ent[kWinMax][8] = {};
        float w[kWinMax][8] = {};
        for (int j = 0; j < nb; ++j) {
            ne[j] = 1 + (int) (rng() % 8);
            for (int i = 0; i < ne[j]; ++i) {
                ent[j][i] = (int) (rng() % n_exp);
                w[j][i] = (float) ((int) (rng() % 2001) - 1000) / 512.0f;
            }
        }
        expect(one_window(nb, ne, ent, w, n_exp, DB, threads), "one fused window");
    }
    if (fails == 0) std::puts("glm_win_tail: the fused tail's completion counters and token waits match the loop");
    return fails == 0 ? 0 : 1;
}