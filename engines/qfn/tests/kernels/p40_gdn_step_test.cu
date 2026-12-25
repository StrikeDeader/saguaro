// tests/kernels/p40_gdn_step_test.cu - PR #23's GDN step kernel (gdn_step_p40, gdn_p40.cuh) against the kernel it
// replaces (gdn_step_norm_multi_kernel, verify_kernels.cu), bit for bit on real Qwen4 GDN shapes, through the
// engine's own entry point kernels::gdn_step_norm_multi - the dispatch the engine's decode and verify windows go
// through.
//
//     p40_gdn_step_test [<first shard .gguf>] [--perturb]
//
// The gdn_p40 setting (env-reads-1313-settings; was SAGUARO_GDN_P40's env) is read once per process from
// the kernel switches' store, so the binary runs itself twice on the same device (one arm each, the
// same seeds) and compares the two output streams word for word: the window's outputs y and the state the call
// leaves.  The arms: the gdn_p40 switch published false (the old kernel) / true (PR #23's), one publish per
// arm; SAGUARO_GDN_SPLIT=0 (the split path
// returns before the dispatch under test); SAGUARO_GDN_COMMIT_SPLIT stays at the engine's default - no case below
// takes the state-only commit shape (t_out_begin >= n_tok) that it intercepts, so the two arms differ only in the
// kernel PR #23 switches.
// Geometry: with a GGUF, the file's own header (the engine's select_geometry_for_file + read_geometry + its
// compiled guard); without one, the engine's compiled Qwen4-35B-A3B config - S 128, h_k 16, h_v 32, C 8192, the
// 30 GDN layers of the 40.  Windows of 1, 2, 4, 8 tokens (GP_MAXT), four call shapes, the engine's own:
//   window   n_keep null, t_out_begin 0:   every token's output, the state read only      (gdn_step_p40<true>)
//   decode   n_keep 1,    t_out_begin 0:   the self-commit decode - one token, the state
//                                          written; what every decode step runs per layer (gdn_step_p40<false>)
//   partial  n_keep null, t_out_begin T/2: a two-group window's second group - the outputs
//                                          from T/2 on, the state read only               (gdn_step_p40<false>)
//   commit   n_keep T,    t_out_begin 0:   the whole window recursed, every output and the
//                                          updated state written                          (gdn_step_p40<false>)
// Time, not just bits: each arm then times its own kernel - per window size, the warm-up then 1000 launches each
// bracketed by CUDA events, the median - and the parent prints old us, new us and the ratio, plus the per-token
// share of a decode step (the T=1 time x the GDN layer count, so the reader can turn it into a % of decode at
// their measured tok/s).
// --perturb: the on arm adds 1 ulp to one output word, which must make the test fail.
// Exit 0: every output identical; 1: a difference; 77: not a Pascal (compute capability 6.x) card - the kernel PR
// #23 adds never runs there; 2: error.
#include "saguaro_qfn/core/geometry_table.hpp"   // select_geometry_for_file, the geometry; gguf_reader.hpp behind it
#include "saguaro_qfn/core/kernel_settings.hpp"   // env-reads-1313-settings: the arm publishes the gdn_p40 switch
#include "saguaro_qfn/core/mem_route.hpp"   // MEM-1: the ledger makes the allocations
#include "saguaro_qfn/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

constexpr int TMAX = 8;   // GP_MAXT: the widest window the kernel PR #23 switches takes
constexpr float EPS = 1e-6f;   // the engine's GDN output-norm eps (verify.cpp)
constexpr int kWarm = 100, kLaunches = 1000;   // the timing's warm-up launches and timed launches per window size

struct Case {
    int T, shape, nk, tb;   // nk < 0: n_keep null; else the device word's value
};

// The window sizes and the four call shapes, in the order both arms run them (decode == commit at T 1, so the
// commit is left out there): 14 cases.
std::vector<Case> case_list() {
    std::vector<Case> c;
    for (int T : {1, 2, 4, 8}) {
        c.push_back({T, 0, -1, 0});          // window
        c.push_back({T, 1, 1, 0});           // decode (the engine's self-commit shape)
        if (T > 1) {
            c.push_back({T, 2, -1, T / 2});  // partial
            c.push_back({T, 3, T, 0});       // commit
        }
    }
    return c;
}

const char* shape_name(int s) {
    static const char* n[] = {"window", "decode", "partial", "commit"};
    return n[s];
}

struct Geo {
    int S, h_k, h_v, C, vd, n_layers, n_qsa, n_gdn;
    std::string src;
};

// The engine's own load-time read: the file's geometry when one is given (select_geometry_for_file picks the
// compiled shape, read_geometry + geometry_unsupported refuse a file the kernels are not compiled for), else the
// compiled Qwen4-35B-A3B config - the model on the P40 box.
Geo load_geo(const std::string& gguf) {
    using namespace strata::core;
    ModelGeometry g;
    Geo out{};
    if (!gguf.empty()) {
        select_geometry_for_file(gguf);
        strata::GgufFile meta(gguf);
        const std::string err = strata::read_geometry(meta, g);
        if (err.empty()) {
            const std::string bad = strata::geometry_unsupported(g);
            if (!bad.empty()) throw std::runtime_error(bad);
        } else
            throw std::runtime_error(err);
        out.src = gguf + "'s header";
    } else {
        select_geometry(true);
        g = qwen4_35b_a3b();
        out.src = "the engine's compiled Qwen4-35B-A3B config";
    }
    out.S = (int) g.ssm_state_size;
    out.h_k = (int) g.ssm_k_heads;
    out.h_v = (int) g.ssm_v_heads;
    out.C = (int) g.ssm_conv_channels;
    out.vd = (int) g.ssm_value_dim;
    out.n_layers = (int) g.n_layers;
    out.n_qsa = (int) g.n_qsa_layers();
    out.n_gdn = (int) g.n_gdn_layers();
    return out;
}

struct Rec {
    int32_t kind;   // 0: a case's records; 1: a timing record (the median us of one window size); 2: the arm is done
    int32_t T;
    int32_t shape;
    int32_t n_y;    // output words
    int32_t n_st;   // state words
    int32_t pad[3];
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "p40_gdn_step_test: CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

bool write_all(int fd, const void* p, size_t n) {
    const char* c = (const char*) p;
    while (n) {
        const ssize_t w = ::write(fd, c, n);
        if (w <= 0) return false;
        c += w; n -= (size_t) w;
    }
    return true;
}
bool read_all(int fd, void* p, size_t n) {
    char* c = (char*) p;
    while (n) {
        const ssize_t r = ::read(fd, c, n);
        if (r <= 0) return false;
        c += r; n -= (size_t) r;
    }
    return true;
}

// ---- one arm: every case, the records to `fd`
int run_arm(const std::string& gguf, bool on, bool perturb, int fd) {
    // env-reads-1313-settings: the arm is the gdn_p40 setting now (was SAGUARO_GDN_P40's env; the switch is
    // read once per process from the store, so the binary still runs itself twice - one publish per arm)
    auto sw = strata::core::kernel_switches();
    sw.gdn_p40 = on;
    strata::core::publish_kernel_switches(sw);
    setenv("SAGUARO_GDN_SPLIT", "0", 1);
    cudaDeviceProp prop;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "p40_gdn_step_test: SKIP (no CUDA device)\n");
        return 77;
    }
    if (prop.major != 6) {   // the gate gdn_p40_on() applies: without it the on arm would run the old kernel too
        std::fprintf(stderr, "p40_gdn_step_test: SKIP (PR #23's kernel runs on Pascal, compute capability 6.x, only; "
                                "this card is %d.%d)\n",
                     prop.major, prop.minor);
        return 77;
    }
    if (on) {   // nits-g4-141 C5 (pr23-kernel-check 2): the on arm must actually run PR #23's kernel.  The
        // dispatch takes the new-kernel path only when gdn_p40_on() (gdn_p40.cuh:103) returns true - the switch
        // this arm published above AND the two calls it makes itself (cudaGetDevice + cudaDeviceGetAttribute
        // ComputeCapabilityMajor == 6) succeeding and reporting Pascal.  The prop.major check above reads
        // cudaGetDeviceProperties, a different call; if gdn_p40_on()'s own query failed anomalously on a working
        // Pascal card the on arm would fall to the OLD kernel, the two-arm compare would then pass vacuously
        // (--perturb too: it perturbs the host copy whichever kernel ran) and PR #23's kernel would go untested.
        // Re-check exactly gdn_p40_on()'s condition so that case is the parent's ERROR (exit 2), never a silent
        // pass.  It mirrors the production predicate's device query; if gdn_p40_on() ever changes its gate this
        // guard changes with it.
        int dev = -1, maj = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj != 6) {
            std::fprintf(stderr, "p40_gdn_step_test: FAIL - the on arm would run the OLD kernel: gdn_p40_on()'s "
                                 "device query did not report Pascal (cudaGetDevice dev %d, major %d), so the "
                                 "two-arm compare would pass without testing PR #23's kernel\n",
                         dev, maj);
            return 2;
        }
    }
    const Geo geo = load_geo(gguf);
    const int S = geo.S, qk = S * geo.h_k;
    std::mt19937 grng(0x6b09e667u);   // the output-norm weight: one per run, every case
    std::normal_distribution<float> gn(0.0f, 0.1f);
    std::vector<float> gamma(S);
    for (auto& x : gamma) x = 1.0f + gn(grng);

    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const size_t n_st = (size_t) S * geo.h_v * S, n_h = (size_t) TMAX * geo.C, n_vd = (size_t) TMAX * geo.vd,
                 n_gb = (size_t) TMAX * geo.h_v;
    float *d_state = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr,
          *d_y = nullptr;
    int32_t* d_nk = nullptr;
    ck(strata::mem_route::routed_cudaMalloc(&d_state, n_st * 4), "state");
    ck(strata::mem_route::routed_cudaMalloc(&d_h, n_h * 4), "h");
    ck(strata::mem_route::routed_cudaMalloc(&d_gate, n_gb * 4), "gate");
    ck(strata::mem_route::routed_cudaMalloc(&d_beta, n_gb * 4), "beta");
    ck(strata::mem_route::routed_cudaMalloc(&d_z, n_vd * 4), "z");
    ck(strata::mem_route::routed_cudaMalloc(&d_y, n_vd * 4), "y");
    ck(strata::mem_route::routed_cudaMalloc(&d_gamma, S * 4), "gamma");
    ck(strata::mem_route::routed_cudaMalloc(&d_nk, 4), "n_keep");
    ck(cudaMemcpy(d_gamma, gamma.data(), S * 4, cudaMemcpyHostToDevice), "gamma");

    std::vector<float> st0(n_st), h((size_t) TMAX * geo.C), gate(n_gb), beta(n_gb), z(n_vd);
    std::vector<float> y, y2;
    // the seeded inputs: the state a normal(0, 0.5), the conv output's q/k rows L2-normalised as gdn_conv leaves
    // them and its v rows O(1), the gates negative (the decay exp(gate) < 1), beta (0, 1], z normal - the same
    // words in both arms, per case
    auto fill = [&](const Case& c) {
        std::mt19937 rng(0x9e3779b9u ^ (uint32_t) (c.T * 131 + c.shape * 97 + 13));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : st0) x = 0.5f * nd(rng);
        for (int t = 0; t < c.T; ++t) {
            float* row = h.data() + (size_t) t * geo.C;
            for (int i = 0; i < 2 * qk; ++i) row[i] = nd(rng);   // q then k
            for (int r = 0; r < 2 * geo.h_k; ++r) {              // unit rows, as gdn_conv leaves them
                float* q = row + (size_t) r * S;
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += (double) q[i] * q[i];
                const float nrm = (float) (1.0 / std::sqrt(ss + 1e-5));
                for (int i = 0; i < S; ++i) q[i] *= nrm;
            }
            for (int i = 2 * qk; i < geo.C; ++i) row[i] = nd(rng);   // v
            for (int i = 0; i < geo.h_v; ++i) {
                gate[(size_t) t * geo.h_v + i] = -(0.5f + 3.0f * (float) (rng() % 1000) / 1000.0f);
                beta[(size_t) t * geo.h_v + i] = (1.0f + (float) (rng() % 100)) / 100.0f;
            }
            for (int i = 0; i < geo.vd; ++i) z[(size_t) t * geo.vd + i] = nd(rng);
        }
    };
    auto upload = [&](const Case& c) {
        ck(cudaMemcpy(d_state, st0.data(), n_st * 4, cudaMemcpyHostToDevice), "state");
        ck(cudaMemcpy(d_h, h.data(), (size_t) c.T * geo.C * 4, cudaMemcpyHostToDevice), "h");
        ck(cudaMemcpy(d_gate, gate.data(), (size_t) c.T * geo.h_v * 4, cudaMemcpyHostToDevice), "gate");
        ck(cudaMemcpy(d_beta, beta.data(), (size_t) c.T * geo.h_v * 4, cudaMemcpyHostToDevice), "beta");
        ck(cudaMemcpy(d_z, z.data(), (size_t) c.T * geo.vd * 4, cudaMemcpyHostToDevice), "z");
        if (c.nk >= 0) ck(cudaMemcpy(d_nk, &c.nk, 4, cudaMemcpyHostToDevice), "n_keep");
    };
    bool perturbed = !perturb;
    const std::vector<Case> cases = case_list();
    for (const Case& c : cases) {
        fill(c);
        upload(c);
        ck(cudaMemset(d_y, 0xFF, (size_t) c.T * geo.vd * 4), "y");
        k::gdn_step_norm_multi(d_state, d_h, geo.C, d_gate, d_beta, d_z, d_gamma, EPS, d_y, geo.h_k, geo.h_v, c.T,
                               c.nk >= 0 ? d_nk : nullptr, (void*) st, c.tb);
        ck(cudaStreamSynchronize(st), "gdn_step_norm_multi");
        y.resize((size_t) c.T * geo.vd);
        y2.resize(n_st);
        ck(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "y");
        ck(cudaMemcpy(y2.data(), d_state, n_st * 4, cudaMemcpyDeviceToHost), "state");
        if (on && !perturbed) {   // the comparison's own check: 1 ulp, one word of the first case's outputs
            uint32_t* w = (uint32_t*) y.data();
            w[0] += 1;
            perturbed = true;
        }
        Rec r{0, c.T, c.shape, (int32_t) y.size(), (int32_t) n_st, {0, 0, 0}};
        if (!write_all(fd, &r, sizeof r) || !write_all(fd, y.data(), y.size() * 4) ||
            !write_all(fd, y2.data(), y2.size() * 4))
            return 2;
    }
    // ---- the time: per window size, the commit shape (n_keep T, t_out_begin 0 - at T 1 the self-commit decode a
    // decode step runs once per GDN layer, state written; at T > 1 the whole window with its state), the warm-up
    // then 1000 launches each bracketed by CUDA events, the median of the 1000.  The state drifts over the launches
    // (each writes the state); the recurrence is contractive (the gates' exp < 1) and no kernel branch reads a
    // value, so the drift cannot bend the times.
    for (int T : {1, 2, 4, 8}) {
        const Case c{T, 3, T, 0};
        fill(c);
        upload(c);
        auto launch = [&] {
            k::gdn_step_norm_multi(d_state, d_h, geo.C, d_gate, d_beta, d_z, d_gamma, EPS, d_y, geo.h_k, geo.h_v,
                                   T, d_nk, (void*) st, 0);
        };
        for (int i = 0; i < kWarm; ++i) launch();
        ck(cudaStreamSynchronize(st), "warm-up");
        std::vector<cudaEvent_t> ev((size_t) 2 * kLaunches);
        for (auto& e : ev) ck(cudaEventCreate(&e), "event");
        for (int i = 0; i < kLaunches; ++i) {
            ck(cudaEventRecord(ev[(size_t) 2 * i], st), "event record");
            launch();
            ck(cudaEventRecord(ev[(size_t) 2 * i + 1], st), "event record");
        }
        ck(cudaStreamSynchronize(st), "timing sync");
        std::vector<double> us((size_t) kLaunches);
        for (int i = 0; i < kLaunches; ++i) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, ev[(size_t) 2 * i], ev[(size_t) 2 * i + 1]), "event elapsed");
            us[(size_t) i] = (double) ms * 1000.0;
        }
        for (auto& e : ev) cudaEventDestroy(e);
        std::nth_element(us.begin(), us.begin() + kLaunches / 2, us.end());
        const double med = us[(size_t) kLaunches / 2];
        Rec r{1, T, 3, 0, 0, {0, 0, 0}};
        if (!write_all(fd, &r, sizeof r) || !write_all(fd, &med, sizeof med)) return 2;
    }
    const Rec done{2, 0, 0, 0, 0, {0, 0, 0}};
    if (!write_all(fd, &done, sizeof done)) return 2;
    for (void* d : {(void*) d_state, (void*) d_h, (void*) d_gate, (void*) d_beta, (void*) d_z, (void*) d_y,
                    (void*) d_gamma, (void*) d_nk})
        strata::mem_route::routed_cudaFree(d);
    cudaStreamDestroy(st);
    return 0;
}

// ---- the parent: start both arms, compare their records word for word
struct Tally {
    long long y_words = 0, y_diffs = 0, st_words = 0, st_diffs = 0, nan_diffs = 0;
    double max_abs = 0, max_rel = 0;
};

float as_f(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }

void compare(Tally& t, const uint32_t* a, const uint32_t* b, size_t n, long long& diffs) {
    diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) continue;
        ++diffs;
        const float x = as_f(a[i]), y = as_f(b[i]);
        if (std::isnan(x) || std::isnan(y)) { ++t.nan_diffs; continue; }
        const double d = std::fabs((double) x - (double) y);
        t.max_abs = std::max(t.max_abs, d);
        t.max_rel = std::max(t.max_rel, d / std::max(std::fabs((double) x), 1e-30));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf, arm;
    int fd = -1;
    bool perturb = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--perturb") perturb = true;
        else if (a == "--arm" && i + 2 < argc) { arm = argv[++i]; fd = std::atoi(argv[++i]); }   // internal: one arm
        else if (gguf.empty() && a[0] != '-') gguf = a;
        else { gguf.clear(); break; }
    }
    if (arm.empty()) {
        const std::vector<Case> cases = case_list();
        Geo geo;
        try {
            geo = load_geo(gguf);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "p40_gdn_step_test: %s\n", e.what());
            return 2;
        }
        std::printf("p40_gdn_step_test: %s: S %d, h_k %d, h_v %d (grid %d blocks of %d threads), C %d, value_dim %d; "
                    "%d GDN layers of %d (%d QSA, interval 4)\n",
                    geo.src.c_str(), geo.S, geo.h_k, geo.h_v, geo.h_v, geo.S * 4, geo.C, geo.vd, geo.n_gdn,
                    geo.n_layers, geo.n_qsa);
        std::printf("p40_gdn_step_test: %zu cases (windows 1, 2, 4, 8 x window/decode/partial/commit) + the time "
                    "per window size%s\n",
                    cases.size(), perturb ? "  (--perturb: one word of the on arm +1 ulp, must FAIL)" : "");
        std::fflush(stdout);

        const auto t0 = std::chrono::steady_clock::now();
        int fds[2][2];
        pid_t pid[2];
        for (int a = 0; a < 2; ++a) {   // arm 0: SAGUARO_GDN_P40=0 (the old kernel), arm 1: PR #23's
            if (pipe(fds[a]) != 0) { std::perror("pipe"); return 2; }
            pid[a] = fork();
            if (pid[a] < 0) { std::perror("fork"); return 2; }
            if (pid[a] == 0) {
                close(fds[a][0]);
                if (a == 1) close(fds[0][0]);   // the on arm keeps the old arm's pipe open until it exits: the
                                                 // streams' EOFs then coincide, as the lockstep read below needs
                std::vector<std::string> args = {"/proc/self/exe"};
                if (!gguf.empty()) args.push_back(gguf);
                args.push_back("--arm");
                args.push_back(a ? "on" : "off");
                args.push_back(std::to_string(fds[a][1]));
                if (perturb) args.push_back("--perturb");
                std::vector<char*> av;
                for (auto& s : args) av.push_back(s.data());
                av.push_back(nullptr);
                execv(av[0], av.data());
                std::perror("execv");
                _exit(2);
            }
            close(fds[a][1]);
        }
        std::vector<Tally> tally(cases.size());
        double old_us[9] = {0}, new_us[9] = {0};   // the median per window size, indexed by T (1, 2, 4, 8)
        bool seen[9] = {false, false, false, false, false, false, false, false, false};
        bool proto = true;
        size_t idx = 0;   // both arms write the cases in case_list()'s order, so the streams pair by position
        for (;;) {
            Rec ra{}, rb{};
            const bool ga = read_all(fds[0][0], &ra, sizeof ra), gb = read_all(fds[1][0], &rb, sizeof rb);
            if (!ga && !gb) break;
            if (ga != gb || ra.kind != rb.kind || ra.T != rb.T || ra.shape != rb.shape || ra.n_y != rb.n_y ||
                ra.n_st != rb.n_st) {
                proto = false;
                break;
            }
            if (ra.kind == 2) continue;   // done
            if (ra.kind == 1) {           // a timing record: the median us of one window size, one per arm
                double oa = 0, ob = 0;
                if (ra.T < 1 || ra.T > 8 || seen[ra.T] || !read_all(fds[0][0], &oa, sizeof oa) ||
                    !read_all(fds[1][0], &ob, sizeof ob)) {
                    proto = false;
                    break;
                }
                old_us[ra.T] = oa;
                new_us[ra.T] = ob;
                seen[ra.T] = true;
                continue;
            }
            if (ra.kind != 0 || idx >= cases.size() || ra.T != cases[idx].T || ra.shape != cases[idx].shape) {
                proto = false;
                break;
            }
            std::vector<uint32_t> va((size_t) ra.n_y + ra.n_st), vb(va.size());
            if (!read_all(fds[0][0], va.data(), va.size() * 4) || !read_all(fds[1][0], vb.data(), vb.size() * 4)) {
                proto = false;
                break;
            }
            Tally& t = tally[idx++];
            long long dy = 0, ds = 0;
            compare(t, va.data(), vb.data(), (size_t) ra.n_y, dy);
            compare(t, va.data() + ra.n_y, vb.data() + ra.n_y, (size_t) ra.n_st, ds);
            t.y_words += ra.n_y;
            t.st_words += ra.n_st;
            t.y_diffs += dy;
            t.st_diffs += ds;
            if (dy || ds)
                std::printf("  T=%d %-8s: %lld output and %lld state words differ\n", ra.T, shape_name(ra.shape), dy,
                            ds);
        }
        if (idx != cases.size() || !(seen[1] && seen[2] && seen[4] && seen[8])) proto = false;   // a stream came up short
        int st[2] = {0, 0};
        for (int a = 0; a < 2; ++a) {
            close(fds[a][0]);
            int ws = 0;
            waitpid(pid[a], &ws, 0);
            st[a] = WIFEXITED(ws) ? WEXITSTATUS(ws) : 2;
        }
        if (st[0] == 77 && st[1] == 77) return 77;
        if (st[0] || st[1] || !proto) {
            std::printf("p40_gdn_step_test: ERROR (arm exit codes %d / %d%s)\n", st[0], st[1],
                        proto ? "" : ", the record streams disagree");
            return 2;
        }
        std::printf("  %2s %-8s %10s %11s %9s %13s %11s %11s\n", "T", "shape", "y words", "state words", "y diff",
                    "state diff", "max abs", "max rel");
        long long bad = 0, words = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            const Tally& t = tally[i];
            std::printf("  %2d %-8s %10lld %11lld %9lld %13lld %11.3e %11.3e%s\n", cases[i].T,
                        shape_name(cases[i].shape), t.y_words, t.st_words, t.y_diffs, t.st_diffs, t.max_abs,
                        t.max_rel, t.nan_diffs ? "  (+NaN words)" : "");
            words += t.y_words + t.st_words;
            bad += t.y_diffs + t.st_diffs;
        }
        std::printf("  the time: median of %d launches a window size after a %d-launch warm-up, the commit shape "
                    "(n_keep T, t_out_begin 0) - at T 1 the self-commit decode a decode step runs once per GDN "
                    "layer, at T > 1 the whole window with its state.  ratio = old / new (> 1: PR #23's kernel is "
                    "faster).\n",
                    kLaunches, kWarm);
        std::printf("   %2s %10s %10s %14s\n", "T", "old us", "new us", "ratio old/new");
        for (int T : {1, 2, 4, 8})
            std::printf("   %2d %10.2f %10.2f %13.3fx\n", T, old_us[T], new_us[T],
                        new_us[T] > 0 ? old_us[T] / new_us[T] : 0.0);
        const double gdn_old = (double) geo.n_gdn * old_us[1], gdn_new = (double) geo.n_gdn * new_us[1];
        std::printf("  %d GDN layers: a decode step runs the T=1 call %d times - old %.1f us of GDN per token, new "
                    "%.1f us.  At R tok/s the decode step is 1e6/R us, so the GDN share is %.1f x R / 1e4 %% old vs "
                    "%.1f x R / 1e4 %% new, and the gain %.1f x R / 1e4 %% of the step is what the end-to-end claim "
                    "(+0.3-0.6 %%) has to beat.\n",
                    geo.n_gdn, geo.n_gdn, gdn_old, gdn_new, gdn_old, gdn_new, gdn_old - gdn_new);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("p40_gdn_step_test: %s (%lld words differ of %lld, %.1f s)\n", bad ? "FAIL" : "PASS", bad, words,
                    secs);
        return bad ? 1 : 0;
    }
    try {
        return run_arm(gguf, arm == "on", perturb, fd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "p40_gdn_step_test: %s\n", e.what());
        return 2;
    }
}