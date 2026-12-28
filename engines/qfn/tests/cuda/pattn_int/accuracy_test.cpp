// tests/cuda/pattn_int/accuracy_test.cpp - is sm61_pattn_scores accurate enough?  Against the exact kernel, on a P40.
//
//   pattn_int_test --bits 8|16 [--device N] CAPTURE...     0 pass, 1 fail, 77 skipped
//
// It sets the switch and calls qsa_pattn_batch, as the engine does; the reference is qsa_pattn_batch_any_arch, which is
// always exact.  (qsa_pattn_parity --bits checks that the kernel computes what it should; this, whether that is good enough.)
//
// 1. Synthetic data, for bugs: no cell may be further off than a max-abs integer query can put it, whatever the data.
// 2. Captured data (capture.cpp), for quality: scores, softmax weights and attention output may move no more than PR #24
//    moves them.  Without captures the answer is "skipped", never "pass": synthetic queries have no real outliers.
#include "inputs.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/kernels/qsa_pattn.hpp"

#include <cfloat>
#include <cstring>

using namespace pattn_int;
namespace k = strata::kernels;

namespace {
// What PR #24's rounding (q8_1, one scale per 32 activations, into attn_q and attn_k) does to these quantities on real
// queries of a sibling model, Qwen3.5-4B: the lower of two prompts.  That change was accepted.
// There a head's best cell scores 9 to 16 nats.  If the captures say something far from that, the limits do not fit them.
enum { SCORE, MOVED, MOVED99, TIE99, OUT, OUT99, SLOPE, N_LIMITS };
const struct { const char* name; double limit; } LIMITS[N_LIMITS] = {
    {"score", 0.025},      // nats, RMS over the cells by their weight, each head's common shift removed (softmax ignores it)
    {"moved", 0.0096},     // share of a head's softmax weight that ends up on other cells: mean over (query, head)
    {"moved99", 0.0168},   //   and its 99th percentile
    {"tie99", 0.091},      // nats, change of the gap between the two best cells where it is under 0.1 (p99)
    {"out", 0.0057},       // attention output, relative error: mean over (query, head)
    {"out99", 0.0179},     //   and its 99th percentile
    {"slope", 0.001},      // |mean| of d(error) / d(score): a one-sided gain does not average out over layers, so it gets
};                         //   a third of the spread PR #24 shows from head to head (0.0030)

struct Result { std::vector<float> blocks, attn; };

Result run(const OnCard& c, bool exact) {
    const Batch& b = c.b;
    Result r;
    r.blocks.resize(block_floats(b.cap, b.n_q));
    r.attn.resize((size_t) b.n_q * G * KV * HD);
    ck(cudaMemset(b.blocks, 0xFF, 2 * r.blocks.size() * 4), "fill");
    ck(cudaMemset(b.attn, 0xFF, r.attn.size() * 4), "fill");
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = G * KV;
    if (!(exact ? k::qsa_pattn_batch_any_arch : k::qsa_pattn_batch)(b.q, b.pools, b.ids, b.steps, b.cap, s, b.blocks, 2 * r.blocks.size(),
                                                                   b.attn, b.n_q, nullptr)) {
        std::puts("FAIL: qsa_pattn_batch declined the batch");
        std::exit(1);
    }
    ck(cudaDeviceSynchronize(), "run");
    ck(cudaMemcpy(r.blocks.data(), b.blocks, r.blocks.size() * 4, cudaMemcpyDeviceToHost), "blocks");
    ck(cudaMemcpy(r.attn.data(), b.attn, r.attn.size() * 4, cudaMemcpyDeviceToHost), "attn");
    return r;
}

// one (query, head)'s scores, from the blocks the value kernel reads: e = exp(score - m) a cell, m a chunk; -inf: no cell
std::vector<double> scores(const Result& r, int cap, int z, int head) {
    std::vector<double> s((size_t) cap, -INFINITY);
    for (int c = 0; c < cap; ++c) {
        const float* blk = &r.blocks[((size_t) (z * KV + head / G) * chunks(cap) + c / CHUNK) * BLK];
        const float e = blk[(head % G) * CHUNK + c % CHUNK], m = blk[G * CHUNK + 2 * CHUNK + head % G];
        if (m != -FLT_MAX && e > 0.0f) s[(size_t) c] = m + std::log((double) e);
    }
    return s;
}

// The most a max-abs integer query can move this score: half a step on every value, all in one direction.
double bound(const Inputs& in, int z, int head, int c, int bits) {
    const int id = in.ids[(size_t) z * in.cap() + c];
    const size_t row = ((size_t) in.table[id / 4] * KV + head / G) * 4 + id % 4;   // (synthetic: rows[i] = i)
    double sum = 0.0;
    for (int g = 0; g < SCALES; ++g) {
        const float* q = &in.q[((size_t) z * G * KV + head) * HD + g * 64];
        double top = 0.0, codes = 0.0;
        for (int d = 0; d < 64; ++d) {
            top = std::max(top, (double) std::fabs(q[d]));
            codes += std::abs(in.k[row * HD + g * 64 + d]);
        }
        sum += top / (bits == 8 ? 127 : 32767) / 2 * codes * synthetic_scale(row * SCALES + g) / 16;
    }
    return sum;
}

bool synthetic_case(const std::string& kind, int bits) {
    Inputs in = synthetic(6, 8192, 0.5, 11);
    const int widths[6] = {2051, 2051, 2048, 130, 1, 0};
    for (int z = 0; z < 6; ++z) in.steps[(size_t) z * k::kStepCount + k::kStepWidth] = widths[z];
    for (size_t p = 0; p < in.table.size(); ++p) if (p % 37 == 5 || (p >= 1990 && p < 2010)) in.table[p] = -1;   // not resident
    for (size_t i = 0; i < in.ks.size(); i += 4 * 1001) in.ks[i] = 0x7C00;   // inf, as old saved sessions hold: it must read as 0
    if (kind == "outliers")   // one value a group at 20x the others: peak / rms 7.4, real queries reach 7.1
        for (size_t i = 0; i < in.q.size(); ++i) in.q[i] = i % 64 == 17 ? std::copysign(9.7f, in.q[i]) : in.q[i] * 0.37f;
    if (kind == "rail") {     // every product at full scale with one sign: the largest integer sums there are
        for (float& x : in.q) x = 1.3f;
        for (size_t i = 0; i < in.k.size(); ++i) in.k[i] = i / HD % 3 ? 127 : -127;
    }
    const OnCard card(in);
    const Result a = run(card, true), b = run(card, false);
    if (kind == "random" && a.attn == b.attn) {   // (not asked of "rail": 8 bits hold those queries exactly)
        std::puts("FAIL: the output is the exact kernel's, bit for bit: sm61_pattn_scores does nothing in this build");
        std::exit(1);
    }
    long cells = 0, over = 0, lost = 0;
    double worst = 0.0;
    for (int z = 0; z < in.n_q(); ++z)
        for (int h = 0; h < G * KV; ++h) {
            const std::vector<double> sa = scores(a, in.cap(), z, h), sb = scores(b, in.cap(), z, h);
            const double best = *std::max_element(sa.begin(), sa.end());
            for (int c = 0; c < in.cap(); ++c) {
                if (std::max(sa[c], sb[c]) < best - 60 || (sa[c] == -INFINITY && sb[c] == -INFINITY)) continue;   // no weight
                ++cells;
                if (sa[c] == -INFINITY || sb[c] == -INFINITY) { ++lost; continue; }   // a masked cell scored, or a cell dropped
                const double share = std::fabs(sb[c] - sa[c]) / (bound(in, z, h, c, bits) + 1e-4);   // 1e-4: float rounding
                worst = std::max(worst, share);
                over += share > 1.0;
            }
        }
    const bool finite = std::all_of(b.attn.begin(), b.attn.end(), [](float x) { return std::isfinite(x); });
    const bool ok = cells > 1000 && over == 0 && lost == 0 && finite;
    std::printf("%s %-8s %ld scores, worst error %.0f%% of the bound, %ld over it, %ld lost or extra cells%s\n", ok ? "ok  " : "FAIL",
                kind.c_str(), cells, 100 * worst, over, lost, finite ? "" : ", output not finite");
    return ok;
}

double quantile(std::vector<double> x, double f) {
    if (x.empty()) return 0.0;
    std::sort(x.begin(), x.end());
    return x[(size_t) (f * (double) (x.size() - 1))];
}
double p99(const std::vector<double>& x) { return quantile(x, 0.99); }
double mean(const std::vector<double>& x) { return x.empty() ? 0.0 : std::accumulate(x.begin(), x.end(), 0.0) / (double) x.size(); }

bool captured_case(const char* path) {
    Inputs in;
    if (!in.file(path, false)) { std::printf("FAIL: cannot read %s\n", path); return false; }
    const OnCard card(in);
    const Result a = run(card, true), b = run(card, false);
    std::vector<double> score2, moved, tie, out, slope, top;
    for (int z = 0; z < in.n_q(); ++z)
        for (int h = 0; h < G * KV; ++h) {
            const std::vector<double> sa = scores(a, in.cap(), z, h), sb = scores(b, in.cap(), z, h);
            const double ma = *std::max_element(sa.begin(), sa.end()), mb = *std::max_element(sb.begin(), sb.end());
            double la = 0, lb = 0, shift = 0, avg = 0, var = 0, cov = 0, err2 = 0, tv = 0;
            for (size_t c = 0; c < sa.size(); ++c) { la += std::exp(sa[c] - ma); lb += std::exp(sb[c] - mb); }
            const auto each = [&](auto f) {   // f(weight, score, error) over the cells that both kernels scored
                for (size_t c = 0; c < sa.size(); ++c)
                    if (std::isfinite(sa[c]) && std::isfinite(sb[c])) f(std::exp(sa[c] - ma) / la, sa[c], sb[c] - sa[c]);
            };
            each([&](double w, double s, double d) { shift += w * d; avg += w * s; });
            each([&](double w, double s, double d) { err2 += w * (d - shift) * (d - shift); var += w * (s - avg) * (s - avg); cov += w * (s - avg) * (d - shift); });
            for (size_t c = 0; c < sa.size(); ++c) tv += std::fabs(std::exp(sb[c] - mb) / lb - std::exp(sa[c] - ma) / la) / 2;
            size_t i = (size_t) (std::max_element(sa.begin(), sa.end()) - sa.begin()), j = i == 0 ? 1 : 0;   // the best two
            for (size_t c = 0; c < sa.size(); ++c) if (c != i && sa[c] > sa[j]) j = c;
            if (sa[i] - sa[j] < 0.1) tie.push_back(std::fabs((sb[i] - sb[j]) - (sa[i] - sa[j])));
            double n2 = 0, d2 = 0;
            for (int d = 0; d < HD; ++d) {
                const double x = a.attn[((size_t) z * G * KV + h) * HD + d], y = b.attn[((size_t) z * G * KV + h) * HD + d];
                n2 += x * x; d2 += (y - x) * (y - x);
            }
            score2.push_back(err2); moved.push_back(tv); out.push_back(std::sqrt(d2 / n2)); slope.push_back(cov / std::max(var, 1e-9)); top.push_back(ma);
        }
    const double got[N_LIMITS] = {std::sqrt(mean(score2)), mean(moved), p99(moved), p99(tie), mean(out), p99(out), std::fabs(mean(slope))};
    bool ok = !(a.attn == b.attn);
    std::string row;
    for (int m = 0; m < N_LIMITS; ++m) {
        const bool good = got[m] <= LIMITS[m].limit;   // (false for a NaN)
        char cell[32];
        std::snprintf(cell, sizeof cell, " %8.5f%c", got[m], good ? ' ' : '!');
        row += cell;
        ok = ok && good;
    }
    std::printf("%s%s  GPU %d layer %d, %d queries from position %d, %zu near ties, best cell %.0f nats\n", ok ? "ok  " : "FAIL",
                row.c_str(), in.head[2], in.head[3], in.n_q(), in.head[4], tie.size(), quantile(top, 0.5));
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    int device = 0, bits = 0;
    std::vector<const char*> captures;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bits") == 0 && i + 1 < argc) bits = std::atoi(argv[++i]);
        else captures.push_back(argv[i]);
    }
    if (bits != 8 && bits != 16) { std::fprintf(stderr, "usage: pattn_int_test --bits 8|16 [--device N] CAPTURE...\n"); return 2; }
    if (!use_sm61(device)) { std::puts("SKIP: no sm_61 card"); return 77; }
    strata::geo::select(true);                     // Qwen4's shape
    strata::core::kernel_switches().sm61_pattn_scores = bits == 8 ? "dp4a" : "dp2a";     // before the engine's first look at it
    bool ok = true;
    for (const char* kind : {"random", "outliers", "rail"}) ok = synthetic_case(kind, bits) && ok;
    if (!captures.empty()) {
        std::printf("\nlimit");
        for (const auto& l : LIMITS) std::printf(" %8.5f ", l.limit);
        std::printf("\n     ");
        for (const auto& l : LIMITS) std::printf(" %8s ", l.name);
        std::puts("");
        for (const char* f : captures) ok = captured_case(f) && ok;
    }
    if (!ok) { std::puts("FAIL"); return 1; }
    if (captures.empty()) { std::puts("SKIP: no bug found, but nothing here says how REAL queries fare: pass captures (capture.cpp)"); return 77; }
    std::puts("PASS");
    return 0;
}
