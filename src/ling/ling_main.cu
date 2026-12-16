#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <deque>
#include <csignal>
#include <condition_variable>
#include <atomic>
#include <fstream>
#include <cstring>
// src/ling/ling_main.cu - maya-ling CLI for Ling-3.2-air (bailingmoe3).
#include "ling_conv_pick.hpp"
#include "ling_drafting.hpp"
#include "ling_model.hpp"
#include "ling_parity.hpp"
#include "ling_restore.hpp"
#include "ling_serve_wire.hpp"
#include "ling_sys.hpp"
#include "ds4_watchdog.hpp"

#include "maya/platform/fatal_trace.hpp"
#include "maya/program/exit_save.hpp"
#include "maya/program/read_beat.hpp"
#include "maya/program/read_layers.hpp"
#include "maya/program/bg_writer.hpp"
#include "maya/program/stall_watch.hpp"   // (PLAN-nhs-other-engines: the batch stall detector's policy and state)

#include "hy4_kernels.cuh"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <numeric>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <random>
#include <stdexcept>
#include <string>
#include <vector>


namespace {

std::vector<int> parse_ints(const std::string& buf) {
    std::vector<int> ids;
    const char* p = buf.c_str();
    while (*p != '\0') {
        if (*p == '-' || std::isdigit((unsigned char) *p)) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end != p) {
                ids.push_back((int) v);
                p = end;
                continue;
            }
        }
        ++p;
    }
    return ids;
}

std::vector<int> read_ids(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string buf((size_t) std::max(0L, sz), '\0');
    if (sz > 0) {
        const size_t got = std::fread(buf.data(), 1, (size_t) sz, f);
        buf.resize(got);
    }
    std::fclose(f);
    return parse_ints(buf);
}

// Run a subprocess directly via argument-list execvp (no shell interpolation, safe with quotes and $(...)).
static bool run_argv_exec(const std::vector<std::string>& argv, std::string* captured_stdout, bool quiet_stderr,
                          int& exit_code, std::string& err) {
    exit_code = -1;
    if (argv.empty() || argv[0].empty()) {
        err = "empty argv";
        return false;
    }
#if defined(_WIN32)
    (void) captured_stdout;
    (void) quiet_stderr;
    err = "subprocess exec is not supported on Windows; pass --prompt-ids / --mmi1 directly";
    return false;
#else
    int pipefd[2] = {-1, -1};
    if (captured_stdout != nullptr) {
        captured_stdout->clear();
        if (::pipe(pipefd) != 0) {
            err = std::string("pipe failed: ") + std::strerror(errno);
            return false;
        }
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) ::close(pipefd[1]);
        err = std::string("fork failed: ") + std::strerror(e);
        return false;
    }
    if (pid == 0) {
        if (pipefd[0] >= 0) ::close(pipefd[0]);
        if (pipefd[1] >= 0) {
            (void) ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
        }
        if (quiet_stderr) {
            const int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void) ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
        }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }
    if (pipefd[1] >= 0) ::close(pipefd[1]);
    if (pipefd[0] >= 0) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof buf);
            if (n > 0) {
                captured_stdout->append(buf, (size_t) n);
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
        ::close(pipefd[0]);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            err = std::string("waitpid failed: ") + std::strerror(errno);
            return false;
        }
    }
    if (WIFEXITED(status)) {
        exit_code = WEXITSTATUS(status);
        return true;
    }
    err = "child terminated by signal";
    return false;
#endif
}

std::vector<int> tokenize(const std::string& bin, const std::string& gguf, const std::string& text) {
    std::string out, err;
    int rc = -1;
    if (!run_argv_exec({bin, "--ids", "-m", gguf, "-p", text}, &out, true, rc, err)) {
        throw std::runtime_error("cannot run " + bin + ": " + err);
    }
    if (rc != 0) throw std::runtime_error(bin + " failed - use --prompt-ids");
    std::vector<int> ids = parse_ints(out);
    if (ids.empty()) throw std::runtime_error(bin + " returned no ids - use --prompt-ids");
    return ids;
}

int sample_host(std::vector<float>& logits, float temp, int top_k, float top_p, std::mt19937& rng) {
    const int V = (int) logits.size();
    if (temp <= 0.0f) return (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> idx((size_t) V);
    std::iota(idx.begin(), idx.end(), 0);
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
    const float max_l = logits[(size_t) idx[0]];
    std::vector<float> probs((size_t) k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp((logits[(size_t) idx[(size_t) i]] - max_l) / temp);
        sum += probs[(size_t) i];
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] = (float) (probs[(size_t) i] / sum);
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 1;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize((size_t) keep);
        idx.resize((size_t) keep);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[(size_t) dist(rng)];
}

void print_mem(const std::vector<int>& gpus) {
    for (int d : gpus) {
        cudaSetDevice(d);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            std::fprintf(stderr, "GPU%d VRAM: %.2f / %.2f GiB used\n", d,
                         (double) (tot - fr) / (double) (1ULL << 30), (double) tot / (double) (1ULL << 30));
        }
    }
#ifdef __linux__
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        double rss_gib = 0.0, hwm_gib = 0.0;
        while (std::fgets(line, sizeof line, f)) {
            unsigned long kb = 0;
            if (std::sscanf(line, "VmRSS: %lu kB", &kb) == 1) rss_gib = (double) kb / (1024.0 * 1024.0);
            if (std::sscanf(line, "VmHWM: %lu kB", &kb) == 1) hwm_gib = (double) kb / (1024.0 * 1024.0);
        }
        std::fclose(f);
        if (rss_gib > 0.0) std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n", rss_gib, hwm_gib);
    }
#elif defined(_WIN32)
    {   // (Windows: the working set and its peak - the same line)
        PROCESS_MEMORY_COUNTERS pm{};
        pm.cb = sizeof pm;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pm, pm.cb) && pm.WorkingSetSize > 0)
            std::fprintf(stderr, "Host RAM: %.2f GiB RSS (peak %.2f GiB)\n",
                         (double) pm.WorkingSetSize / (double) (1ULL << 30),
                         (double) pm.PeakWorkingSetSize / (double) (1ULL << 30));
    }
#endif
}

}  // namespace


#ifdef _WIN32
#include <io.h>
static long ling_read_stdin(char* buf, size_t n) { return (long) _read(0, buf, (unsigned) n); }
#else
static long ling_read_stdin(char* buf, size_t n) { return (long) ::read(0, buf, n); }
#endif

struct CliPic {
    int64_t start = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    uint64_t hash = 0;
};

// Cap total raw RGB bytes across all pictures in a single request (256 MiB ~= twenty-one 2048x2048 images).
static constexpr size_t kMaxRequestPicBytes = 256ULL << 20;

static bool path_within_temp_dir(const std::string& path, std::string& err) {
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path(), ec);
    if (ec) {
        err = "cannot resolve temp directory";
        return false;
    }
    const std::filesystem::path target = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
    if (ec) {
        err = path + ": cannot resolve picture path";
        return false;
    }
    auto bi = base.begin(), ti = target.begin();
    for (; bi != base.end(); ++bi, ++ti) {
        if (ti == target.end() || *bi != *ti) {
            err = path + ": GENI picture file must reside inside temp directory";
            return false;
        }
    }
    return true;
}

static bool read_mmi1_file(const std::string& path, std::vector<CliPic>& out, std::string& err,
                           bool restrict_temp = false) {
    out.clear();
    if (restrict_temp && !path_within_temp_dir(path, err)) return false;
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 || !f.read((char*) &n, 4) || n < 0 || n > 4096) {
        err = path + ": invalid MMI1 picture file";
        return false;
    }
    size_t total_bytes = 0;
    for (int i = 0; i < n; ++i) {
        CliPic q;
        int64_t st = 0;
        int32_t wh[2] = {0, 0};
        if (!f.read((char*) &st, 8) || !f.read((char*) wh, 8) || wh[0] <= 0 || wh[1] <= 0 ||
            (int64_t) wh[0] * (int64_t) wh[1] > (1LL << 26)) {
            err = path + ": invalid or truncated picture " + std::to_string(i);
            return false;
        }
        const uint64_t px = (uint64_t) wh[0] * (uint64_t) wh[1];
        const uint64_t pic_bytes_u64 = px * 3ULL;
        if (pic_bytes_u64 > (uint64_t) (kMaxRequestPicBytes - total_bytes)) {
            err = path + ": total picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        total_bytes += (size_t) pic_bytes_u64;
        q.start = st;
        q.width = wh[0];
        q.height = wh[1];
        q.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) q.rgb.data(), (std::streamsize) q.rgb.size())) {
            err = path + ": truncated pixel data for picture " + std::to_string(i);
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const uint8_t* b, size_t k) { for (size_t j = 0; j < k; ++j) h = (h ^ b[j]) * 1099511628211ull; };
        mix((const uint8_t*) wh, 8);
        mix(q.rgb.data(), q.rgb.size());
        q.hash = h;
        out.push_back(std::move(q));
    }
    return true;
}

static bool read_ppm_or_image(const std::string& path, const ling::VisionGeo& g, CliPic& out, std::string& err) {
    // Fast native binary PPM (P6) reader; falls back to Python Pillow bicubic smart-resize via direct execvp (no shell).
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open image: " + path;
        return false;
    }
    char m[2] = {};
    f.read(m, 2);
    if (m[0] == 'P' && m[1] == '6') {
        auto next_tok = [&]() -> std::string {
            std::string s;
            char ch;
            while (f.get(ch)) {
                if (ch == '#') {
                    while (f.get(ch) && ch != '\n') {}
                } else if (!std::isspace((unsigned char) ch)) {
                    s.push_back(ch);
                    break;
                }
            }
            while (f.get(ch) && !std::isspace((unsigned char) ch)) s.push_back(ch);
            return s;
        };
        const int w = std::atoi(next_tok().c_str());
        const int h = std::atoi(next_tok().c_str());
        const int mv = std::atoi(next_tok().c_str());
        if (w <= 0 || h <= 0 || mv != 255) {
            err = path + ": invalid P6 PPM header";
            return false;
        }
        const uint64_t pic_bytes_u64 = (uint64_t) w * (uint64_t) h * 3ULL;
        if ((uint64_t) w * (uint64_t) h > (1ULL << 26) || pic_bytes_u64 > (uint64_t) kMaxRequestPicBytes) {
            err = path + ": picture bytes exceed limit (" + std::to_string(kMaxRequestPicBytes >> 20) + " MiB)";
            return false;
        }
        out.width = w;
        out.height = h;
        out.rgb.resize((size_t) pic_bytes_u64);
        if (!f.read((char*) out.rgb.data(), (std::streamsize) out.rgb.size())) {
            err = path + ": truncated P6 PPM";
            return false;
        }
        return true;
    }
    f.close();
#if defined(_WIN32)
    err = "non-PPM --image decoding is not supported on Windows; pass a factor-32 P6 PPM / MMI1 file";
    return false;
#else
    std::string tmpl = (std::filesystem::temp_directory_path() / "ling_img_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const int tmp_fd = ::mkstemp(tmpl_buf.data());
    if (tmp_fd < 0) {
        err = std::string("cannot create temp image file: ") + std::strerror(errno);
        return false;
    }
    ::close(tmp_fd);
    const std::string tmp(tmpl_buf.data());
    struct TempGuard {
        std::string p;
        ~TempGuard() { if (!p.empty()) std::remove(p.c_str()); }
    } tmp_guard{tmp};

    const char* py_code =
        "import math,struct,sys; from PIL import Image,ImageOps; "
        "im=ImageOps.exif_transpose(Image.open(sys.argv[1])); "
        "bg=Image.new('RGB',im.size,(255,255,255)); "
        "im=Image.alpha_composite(bg.convert('RGBA'),im.convert('RGBA')).convert('RGB') if im.mode in ('RGBA','LA','PA') else im.convert('RGB'); "
        "h,w=im.height,im.width; f=int(sys.argv[3]); mn,mx=int(sys.argv[4]),int(sys.argv[5]); "
        "rh=max(f,round(h/f)*f); rw=max(f,round(w/f)*f); "
        "s=math.sqrt(mx/(h*w)) if rh*rw>mx else (math.sqrt(mn/(h*w)) if rh*rw<mn else 1.0); "
        "rh=max(f,(math.floor(h*s/f) if rh*rw>mx else math.ceil(h*s/f))*f) if s!=1.0 else rh; "
        "rw=max(f,(math.floor(w*s/f) if rh*rw>mx else math.ceil(w*s/f))*f) if s!=1.0 else rw; "
        "im=im.resize((rw,rh),Image.BICUBIC) if (rw,rh)!=im.size else im; "
        "open(sys.argv[2],'wb').write(struct.pack('<4siqii',b'MMI1',1,0,rw,rh)+im.tobytes())";
    const char* py_exe = std::getenv("LING_PYTHON");
    const std::string py_bin = (py_exe && *py_exe) ? std::string(py_exe) : std::string("python3");
    int rc = -1;
    std::string exec_err;
    if (!run_argv_exec({py_bin, "-c", py_code, path, tmp, std::to_string(g.factor()),
                        std::to_string(g.min_pixels), std::to_string(g.max_pixels)},
                       nullptr, false, rc, exec_err) ||
        rc != 0) {
        err = "image decode failed (install Pillow or pass a factor-32 P6 PPM / MMI1 file)";
        return false;
    }
    std::vector<CliPic> pics;
    const bool ok = read_mmi1_file(tmp, pics, err);
    if (!ok || pics.empty()) return false;
    out = std::move(pics[0]);
    return true;
#endif
}



namespace {

static std::atomic<bool> g_sig_quit{false};
static std::atomic<bool> g_wd_busy{false};
static std::atomic<uint64_t> g_wd_beats{0};
static std::atomic<const char*> g_wd_stage{"idle"};

static void ling_sig_handler(int) {
    g_sig_quit.store(true);
}

static void beat(const char* stage = nullptr) {
    if (stage != nullptr) g_wd_stage.store(stage);
    g_wd_beats.fetch_add(1, std::memory_order_relaxed);
}

static void log_env_settings() {
    // Only variables something reads: the CUDA runtime reads CUDA_VISIBLE_DEVICES, the rest are read with getenv in
    // src/ling (the cache and drafting are the --kv / --drafting flags; MAYA_ENGINE_QUIT_S is the server's).
    // serve/test_ling_shared.py checks that every name here is read.
    static const char* kVars[] = {
        "CUDA_VISIBLE_DEVICES", "LING_PROFILE", "LING_CAL_FILE", "LING_SEAM_DIR",
        "LING_WATCHDOG_S", "LING_PYTHON"
    };
    std::ostringstream os;
    os << "ling env:";
    for (const char* k : kVars) {
        const char* v = std::getenv(k);
        os << " " << k << "=" << (v && *v ? v : "<unset>");
    }
    std::fprintf(stderr, "%s\n", os.str().c_str());
}

// Prompt lookup (suffix drafter): find longest recent suffix match of length [2..8] in token history, propose up to max_k tokens.
static void suffix_draft(const std::vector<int>& hist, int max_k, std::vector<int>& out) {
    out.clear();
    if (max_k <= 0 || hist.size() < 4) return;
    const size_t n = hist.size();
    const size_t max_gram = std::min<size_t>(8, n - 1);
    const size_t scan_lo = n > 16384 ? n - 16384 : 0;
    for (size_t g = max_gram; g >= 2; --g) {
        // Search backwards so most recent match wins (critical for code/text edits)
        if (n < g + 2) continue;
        for (size_t pos = n - g - 1; ; --pos) {
            bool eq = true;
            for (size_t j = 0; j < g; ++j) {
                if (hist[pos + j] != hist[n - g + j]) { eq = false; break; }
            }
            if (eq) {
                const size_t avail = n - (pos + g);
                const size_t take = std::min<size_t>((size_t) max_k, avail);
                for (size_t k = 0; k < take; ++k) out.push_back(hist[pos + g + k]);
                return;
            }
            if (pos <= scan_lo) break;
        }
    }
}

struct DraftDecision {
    bool use_mtp = false;
    bool use_lookup = true;
    int base_k = 1;
    int max_k = 2;
    float cum_min = 0.25f;
    double gain_pct = 0.0;
};

// Calibrate drafting once per PC on 3 short synthetic probes (chat / code / tool-call) and persist in keyed cal file.
static DraftDecision calibrate_drafting(ling::Model& model, bool force_recal) {
    DraftDecision dec;
    dec.use_lookup = true;
    if (!model.has_mtp() || model.opts().repeatable) {
        dec.use_mtp = false;
        return dec;
    }
    const std::string& cf = model.cal_file();
    const std::string& ck = model.cal_key();
    if (!force_recal && !cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        if (rec.count("draft_mtp") && rec.count("draft_gain")) {
            dec.use_mtp = (rec["draft_mtp"] == "1");
            dec.base_k = rec.count("draft_k") ? std::max(1, std::atoi(rec["draft_k"].c_str())) : 1;
            dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
            dec.gain_pct = std::atof(rec["draft_gain"].c_str());
            std::fprintf(stderr, "ling draft-cal: cached mtp=%d base_k=%d gain=%+.1f%% lookup=1 (key=%s)\n",
                         dec.use_mtp ? 1 : 0, dec.base_k, dec.gain_pct, ck.c_str());
            return dec;
        }
    }
    const int V = model.cfg().vocab;
    // 3 short domain probes (chat / code / tool-call style token patterns)
    const std::vector<std::vector<int>> probes = {
        {1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100},
        {1, 150, 250, 350, 450, 150, 250, 350, 450, 550, 650, 750},
        {1, 120, 220, 320, 420, 520, 620, 720, 820, 920, 1020, 1120},
    };
    auto time_mode = [&](int mk) -> double {
        double tot_s = 0.0;
        int tot_tok = 0;
        for (const auto& raw : probes) {
            std::vector<int> pr;
            for (int x : raw) pr.push_back(x % std::max(16, V - 16));
            model.reset();
            const float* lg = model.prefill(pr.data(), (int) pr.size(), 0);
            int cur = model.argmax_logits(lg);
            int pos = (int) pr.size();
            const auto t0 = std::chrono::steady_clock::now();
            int prod = 0;
            std::vector<int> dr;
            std::vector<float> cfv;
            while (prod < 16 && pos < model.max_ctx() - 2) {
                if (mk == 0) {
                    lg = model.step(cur, pos++);
                    cur = model.argmax_logits(lg);
                    ++prod;
                } else {
                    model.mtp_draft(cur, pos, mk, 0.45f, dr, cfv, 0.25f, 0.25f);
                    const int K = (int) dr.size();
                    if (K == 0) {
                        lg = model.step(cur, pos++);
                        cur = model.argmax_logits(lg);
                        ++prod;
                    } else {
                        int wt[ling::Model::kMaxWin];
                        wt[0] = cur;
                        for (int i = 0; i < K; ++i) wt[1 + i] = dr[(size_t) i];
                        const float* wl = model.step_window(wt, 1 + K, pos);
                        int pred[ling::Model::kMaxWin];
                        model.argmax_rows(wl, 1 + K, pred);
                        int kept = 0;
                        while (kept < K && pred[kept] == dr[(size_t) kept]) ++kept;
                        model.commit_window(1 + kept, 1 + K, pos, wt);
                        pos += 1 + kept;
                        prod += 1 + kept;
                        cur = pred[kept];
                    }
                }
            }
            tot_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            tot_tok += prod;
        }
        model.reset();
        return tot_s > 0.0 ? (double) tot_tok / tot_s : 0.0;
    };
    const double tps0 = time_mode(0);
    const double tps1 = time_mode(1);
    const double tps2 = time_mode(2);
    const double best_mtp = std::max(tps1, tps2);
    const double gain = tps0 > 0.0 ? 100.0 * (best_mtp - tps0) / tps0 : 0.0;
    dec.gain_pct = gain;
    dec.use_mtp = (gain >= 3.0);
    dec.base_k = (tps2 > tps1 * 1.02) ? 2 : 1;
    dec.max_k = std::min(ling::Model::kMaxWin - 1, dec.base_k + 1);
    if (!cf.empty()) {
        auto rec = ling::sys::cal_load(cf, ck);
        char gb[32];
        std::snprintf(gb, sizeof gb, "%.2f", gain);
        rec["draft_mtp"] = dec.use_mtp ? "1" : "0";
        rec["draft_k"] = std::to_string(dec.base_k);
        rec["draft_gain"] = gb;
        ling::sys::cal_save(cf, ck, rec);
    }
    std::fprintf(stderr, "ling draft-cal: measured none=%.2f mtp1=%.2f mtp2=%.2f t/s -> gain=%+.1f%% keep_mtp=%d base_k=%d\n",
                 tps0, tps1, tps2, gain, dec.use_mtp ? 1 : 0, dec.base_k);
    return dec;
}

}  // namespace

namespace {

struct ServeLines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<bool> stop{false};
    std::atomic<bool> wrap{false};
    // --parallel (L9, multi): `STOP <rid>` / `PAUSE <rid> [keep]` reach one request alone (serve/server.py:2628,
    // :2744 route them per request); a bare STOP / PAUSE (rid 0) reaches every one. The solo fields above stay
    // exactly what they were: with multi off the reader fills those and nothing else.
    std::atomic<bool> multi{false};
    std::vector<long long> stop_rids;
    std::map<long long, bool> pause_rids;   // rid -> its keep bit (the slice's first cut)
    bool stop_all = false;                  // (a bare `STOP`, multi: every request)
    bool pause_all = false;
    bool pause_all_keep = false;
    // The per-request cut flag the act itself watches - a STOP / PAUSE arms it right here (the reader's thread),
    // so a prompt piece mid-air aborts at its next block exactly as solo's &in.stop does, and a decode tick sees
    // it at its next token.  armed while the request lives; forget() lets a late line of a finished one go by.
    std::map<long long, std::atomic<bool>*> cut_flags;
    // The rids of the GEN lines the loop has queued (`waiting`) but not admitted yet: the queue's own half of
    // "which requests exist", the loop marking them in when a line joins the queue and out when its admit runs.
    // Together with cut_flags and the still-unread lines of `q` they answer the reader's question - is a
    // `STOP <rid>` / `PAUSE <rid>` naming a request that exists? - so a late line of an already-released one
    // (serve/server.py writes exactly such a STOP when a consumer stops early) cannot sit in the lists for the
    // engine's life.  A line naming nobody gets dropped where it lands; one that falls in the hair-thin window
    // between a GEN leaving `q` and its rid being marked is lost the way an engine not honouring a STOP loses
    // it (serve/server.py's bounded drain then reads the request's own DONE when it finishes normally).
    std::set<long long> pending_rids;
    void arm(long long rid, std::atomic<bool>* f) {
        std::lock_guard<std::mutex> lk(mu);
        cut_flags[rid] = f;
    }
    void mark_pending(long long rid) {
        std::lock_guard<std::mutex> lk(mu);
        pending_rids.insert(rid);
    }
    void unmark_pending(long long rid) {
        std::lock_guard<std::mutex> lk(mu);
        pending_rids.erase(rid);
    }
    bool rid_known_locked(long long rid) {   // (the reader, holding mu: live, queued by the loop, or its GEN
                                             //  is still a line of q - the server numbers rids from 1 and
                                             //  never reuses one, so a name none of them holds is gone)
        if (cut_flags.count(rid) || pending_rids.count(rid)) return true;
        const std::string pat = " rid=" + std::to_string(rid);
        for (const std::string& l : q) {
            if (l.rfind("GEN ", 0) != 0 && l.rfind("GENI ", 0) != 0) continue;
            // (" rid=5" is a substring of " rid=50": the token must END at a non-digit - a space or the line's
            //  end - or rid 5 would answer for a queued rid 50 and its dead name would sit in the lists again)
            for (size_t p = l.find(pat); p != std::string::npos; p = l.find(pat, p + 1)) {
                const size_t e = p + pat.size();
                if (e == l.size() || l[e] < '0' || l[e] > '9') return true;
            }
        }
        return false;
    }
    bool stopped(long long rid) {
        std::lock_guard<std::mutex> lk(mu);
        return stop_all || std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    bool paused(long long rid, bool& keep) {
        std::lock_guard<std::mutex> lk(mu);
        if (pause_all) { keep = pause_all_keep; return true; }
        const auto it = pause_rids.find(rid);
        if (it == pause_rids.end()) return false;
        keep = it->second;
        return true;
    }
    void forget(long long rid) {   // (the request is over: a late STOP / PAUSE of it changes nothing)
        std::lock_guard<std::mutex> lk(mu);
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), rid), stop_rids.end());
        pause_rids.erase(rid);
        cut_flags.erase(rid);
    }
    // (QUIT, multi: stop every request now - serve/server.py's close() then reads each one's DONE before the
    //  process ends.  The bare `STOP` it writes first has already armed the live ones; this catches the rest.)
    void stop_all_and_arm() {
        std::lock_guard<std::mutex> lk(mu);
        stop_all = true;
        for (auto& kv : cut_flags) kv.second->store(true);
    }

   private:
    void arm_cut_locked(long long rid) {   // (the reader's STOP / PAUSE: arm the request's own cut, rid 0: every)
        if (rid == 0) {
            for (auto& kv : cut_flags) kv.second->store(true);
            return;
        }
        const auto it = cut_flags.find(rid);
        if (it != cut_flags.end()) it->second->store(true);
    }

   public:
    // PAUSE (the server's fair slices and priority preemptions, GLM's wire at src/program/generate.cpp:1320): the cut
    // of an in-flight request whose state STAYS - the answer side keeps the live conversation at the token reached
    // (the decode has fed every token it wrote), the read side stands at its deepest restore point, and the same
    // prompt next re-reads only the rest.  The cut itself arms through `stop`, which is what the prefill stop-flag
    // and the decode tick already watch; `pause` is the word that says the state stays instead of going back clean,
    // and `pause_keep` is `PAUSE keep`'s set-the-prompt-aside ask (ling::wire::classify_control_line).
    std::atomic<bool> pause{false};
    std::atomic<bool> pause_keep{false};
    bool eof = false;

    void start() {
        std::thread([this] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = ling_read_stdin(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    const ling::wire::ControlHit hit = ling::wire::classify_control_line(l);
                    if (hit.kind == ling::wire::Control::Stop) {
                        if (multi.load()) {   // (--parallel: STOP <rid> ends that request alone; a bare STOP every one)
                            std::lock_guard<std::mutex> lk(mu);
                            // (a rid no live, queued or still-unread request carries is a request that is already
                            //  over: the cut goes nowhere, and queueing the name would keep it for the engine's
                            //  life - drop the line where it lands, say nothing (this thread writes no output))
                            if (hit.rid == 0) stop_all = true;
                            else if (rid_known_locked(hit.rid)) stop_rids.push_back(hit.rid);
                            arm_cut_locked(hit.rid);
                        } else {
                            stop.store(true);
                        }
                        continue;
                    }
                    if (hit.kind == ling::wire::Control::Pause) {
                        if (multi.load()) {   // (--parallel: PAUSE <rid> [keep] pauses that one request; the state
                            std::lock_guard<std::mutex> lk(mu);   //  rule is the bare PAUSE's, per request)
                            if (hit.rid == 0) { pause_all = true; pause_all_keep = hit.keep; }
                            else if (rid_known_locked(hit.rid)) pause_rids[hit.rid] = hit.keep;   // (gone rid: dropped)
                            arm_cut_locked(hit.rid);   // (the pause's cut lands as a STOP too, per request)
                        } else {
                            pause_keep.store(hit.keep);
                            pause.store(true);
                            stop.store(true);   // the cut lands as a STOP; `pause` says the state is kept with it
                        }
                        continue;
                    }
                    if (hit.kind == ling::wire::Control::Wrap) {
                        wrap.store(true);
                        continue;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back(std::move(l));
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        }).detach();
    }

    // (a bare STOP, multi: stop_all stands, every request is cut and every later one would be cut the moment it
    //  is admitted - the loop's close shape after it is the QUIT's: end once every request has written its DONE.
    //  serve/server.py writes the bare forms only on stop/restart paths; a manual or third-party writer of one
    //  gets an engine that ends instead of one that stays live and deaf)
    bool closing() {
        std::lock_guard<std::mutex> lk(mu);
        return multi.load() && stop_all;
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        // (stop_all under the same lock: an idle multi loop must wake for a bare STOP too; solo never sets it)
        while (q.empty() && !eof && !g_sig_quit.load() && !(multi.load() && stop_all)) {
            cv.wait_for(lk, std::chrono::milliseconds(50));
        }
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }

    // --parallel (L9): take a line that is ALREADY there (an idle multi loop waits on next() instead) - a
    // queued STOP <rid> or GEN outranks another turn of the round.
    bool next_now(std::string& out) {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

struct ServeReq {
    long long rid = 0;         // (--parallel: the GEN's rid=<id>; the request's own lines carry it back)
    int max_new = 256;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    uint64_t seed = 0;
    int pen_n = 64;
    float pen_repeat = 1.0f;
    float pen_freq = 0.0f;
    float pen_present = 0.0f;
    int64_t think_budget = 0;
    int think_end = -1;
    int spec = -2;         // -2 = inherit default, 0 = off, >0 = fixed, -1 = auto
    int suffix_draft = -1; // -1 = inherit default, 0 = off, 1 = on
    float spec_cum = -1.0f;
    std::vector<size_t> marks;
    size_t shared_mark = 0;
    size_t tail_mark = 0;
    std::string file;
    std::vector<int> ids;
};

static bool parse_serve_gen(const std::string& line, ServeReq& r) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    if (!(is >> r.max_new)) return false;
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (geni && r.file.empty()) {
                r.file = tok;
                continue;
            }
            auto push_id = [&](const std::string& s_id) -> bool {
                if (s_id.empty()) return false;
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(s_id.c_str(), &end, 10);
                if (errno == ERANGE || end == s_id.c_str() || *end != '\0' || v < INT_MIN || v > INT_MAX)
                    return false;
                r.ids.push_back((int) v);
                return true;
            };
            std::string cur;
            for (char ch : tok) {
                if (ch == ',') {
                    if (!push_id(cur)) return false;
                    cur.clear();
                } else {
                    cur.push_back(ch);
                }
            }
            if (!push_id(cur)) return false;
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") {
            const int sv = std::atoi(v.c_str());
            if (sv == 1) r.spec = -1;  // spec=1 enables engine drafting (spec=0 disables it)
            else if (sv <= 0) r.spec = 0;
            else r.spec = std::min(sv, ling::Model::kMaxWin - 1);
        } else if (k == "suffix_draft" || k == "lookup") {
            r.suffix_draft = std::atoi(v.c_str()) != 0 ? 1 : 0;
        } else if (k == "spec_cum") {
            r.spec_cum = std::strtof(v.c_str(), nullptr);
        } else if (k == "rid") {
            r.rid = std::strtoll(v.c_str(), nullptr, 10);   // (--parallel: which request this GEN is)
        } else if (k == "shared") {
            r.shared_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "tail") {
            r.tail_mark = (size_t) std::max(0, std::atoi(v.c_str()));
        } else if (k == "marks") {
            for (int mv : parse_ints(v)) if (mv > 0) r.marks.push_back((size_t) mv);
        }
    }
    return !r.ids.empty();
}

static bool has_penalties(const ServeReq& r) {
    return (r.pen_n != 0) &&
           (std::fabs(r.pen_repeat - 1.0f) > 1e-6f || std::fabs(r.pen_freq) > 1e-6f || std::fabs(r.pen_present) > 1e-6f);
}

// Compute filtered probability distribution over top candidates (returns sorted (id, prob) pairs summing to 1.0).
static std::vector<std::pair<int, double>> build_target_dist(const float* logits, int V, const ServeReq& r,
                                                             const std::vector<int>& hist) {
    std::vector<float> pen_buf;
    const float* lg = logits;
    if (has_penalties(r) && !hist.empty()) {
        pen_buf.assign(logits, logits + V);
        std::unordered_map<int, int> cnt;
        const size_t n_h = hist.size();
        const size_t start = (r.pen_n > 0 && (size_t) r.pen_n < n_h) ? (n_h - (size_t) r.pen_n) : 0;
        for (size_t i = start; i < n_h; ++i) {
            const int id = hist[i];
            if (id >= 0 && id < V) cnt[id]++;
        }
        for (const auto& kv : cnt) {
            float& v = pen_buf[(size_t) kv.first];
            if (std::fabs(r.pen_repeat - 1.0f) > 1e-6f) v = v > 0.0f ? (v / r.pen_repeat) : (v * r.pen_repeat);
            v -= (float) kv.second * r.pen_freq + r.pen_present;
        }
        lg = pen_buf.data();
    }

    auto cmp_desc = [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second > b.second || (a.second == b.second && a.first < b.first);
    };
    const float inv_t = r.temperature > 0.0f ? 1.0f / r.temperature : 0.0f;
    std::vector<std::pair<int, float>> cands;
    int best_id = 0;
    if (r.temperature > 0.0f && r.top_k > 0 && r.top_k < V) {
        // top_k set: keep the k best in a small heap (its front the worst kept) in one pass, rather than listing every
        // logit within 40/T of the best (at T = 1 nearly the whole vocabulary, ~3 ms a row on the CPU) and selecting.
        // The same order (value, then id) picks the same k, and the cut below drops the same ones: the same dist.
        cands.reserve((size_t) r.top_k);
        for (int i = 0; i < r.top_k; ++i) cands.push_back({i, lg[i]});
        std::make_heap(cands.begin(), cands.end(), cmp_desc);
        float worst = cands.front().second;
        for (int i = r.top_k; i < V; ++i) {
            if (lg[i] > worst) {   // (an equal value has a higher id, so it ranks below every kept one)
                std::pop_heap(cands.begin(), cands.end(), cmp_desc);
                cands.back() = {i, lg[i]};
                std::push_heap(cands.begin(), cands.end(), cmp_desc);
                worst = cands.front().second;
            }
        }
        std::sort(cands.begin(), cands.end(), cmp_desc);
        const float cut = cands[0].second - 40.0f * r.temperature;
        while (cands.back().second < cut) cands.pop_back();
    } else {
        float best_v = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > best_v) {
                best_v = lg[i];
                best_id = i;
            }
        }
        if (r.temperature <= 0.0f) return {{best_id, 1.0}};

        const float cut = best_v - 40.0f * r.temperature;
        cands.reserve(256);
        for (int i = 0; i < V; ++i) {
            if (lg[i] >= cut) cands.push_back({i, lg[i]});
        }
        if (cands.empty()) return {{best_id, 1.0}};
        if (r.top_k > 0 && (int) cands.size() > r.top_k) {
            std::nth_element(cands.begin(), cands.begin() + r.top_k, cands.end(), cmp_desc);
            cands.resize((size_t) r.top_k);
        }
        std::sort(cands.begin(), cands.end(), cmp_desc);
    }
    best_id = cands[0].first;

    std::vector<std::pair<int, double>> dist;
    dist.reserve(cands.size());
    double sum = 0.0;
    const float m = cands[0].second;
    for (const auto& kv : cands) {
        const double p = std::exp((double) (kv.second - m) * (double) inv_t);
        dist.push_back({kv.first, p});
        sum += p;
    }
    if (sum <= 0.0) return {{best_id, 1.0}};
    for (auto& kv : dist) kv.second /= sum;

    if (r.min_p > 0.0f && dist.size() > 1) {
        const double thr = (double) r.min_p * dist[0].second;
        size_t keep = 1;
        while (keep < dist.size() && dist[keep].second >= thr) ++keep;
        dist.resize(keep);
    }
    if (r.top_p > 0.0f && r.top_p < 1.0f && dist.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            cum += dist[i].second;
            keep = i + 1;
            if (cum >= (double) r.top_p) break;
        }
        dist.resize(std::max<size_t>(1, keep));
    }
    double norm = 0.0;
    for (const auto& kv : dist) norm += kv.second;
    if (norm > 0.0) {
        for (auto& kv : dist) kv.second /= norm;
    }
    return dist;
}

static int draw_from_dist(const std::vector<std::pair<int, double>>& dist, std::mt19937_64& rng, int exclude_id = -1) {
    if (dist.empty()) return 0;
    double total = 0.0;
    for (const auto& kv : dist)
        if (kv.first != exclude_id) total += kv.second;
    if (total <= 0.0) return dist[0].first;
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng);
    for (const auto& kv : dist) {
        if (kv.first == exclude_id) continue;
        r -= kv.second;
        if (r <= 0.0) return kv.first;
    }
    for (auto it = dist.rbegin(); it != dist.rend(); ++it)
        if (it->first != exclude_id) return it->first;
    return dist[0].first;
}

static int serve_loop(ling::Model& model, int default_spec_k, float default_floor, float default_cum,
                      int default_lookup, bool recalibrate_draft, bool draft_measure) {
    const ling::Config& c = model.cfg();
    const bool has_mtp = model.has_mtp();

#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, ling_sig_handler);
    std::signal(SIGTERM, ling_sig_handler);

    // Watchdog thread: detects stalled prefill/decode stage and names it before exiting with code 3
    double wd_limit_s = 600.0;
    if (const char* ws = std::getenv("LING_WATCHDOG_S")) wd_limit_s = std::atof(ws);
    std::atomic<bool> wd_stop{false};
    std::thread wd_thread([&] {
        maya::ds4::StallRule rule{wd_limit_s};
        const auto t_boot = std::chrono::steady_clock::now();
        while (!wd_stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (wd_stop.load()) break;
            const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
            if (rule.stalled(g_wd_busy.load(), g_wd_beats.load(), now_s)) {
                const char* stg = g_wd_stage.load();
                std::fprintf(stderr, "saguaro ling: WATCHDOG stalled > %.0fs in stage '%s' (issue #29); aborting\n",
                             wd_limit_s, stg ? stg : "unknown");
                std::fflush(stderr);
                ::_exit(3);
            }
        }
    });
    struct WdJoin {
        std::atomic<bool>& stop;
        std::thread& th;
        ~WdJoin() {
            stop.store(true);
            if (th.joinable()) th.join();
        }
    } wd_guard{wd_stop, wd_thread};

    // PLAN-nhs-other-engines: the batch stall detector (the no-hard-stalls rule - nothing in normal serving may
    // freeze every conversation for seconds - ported from QFN's stall_watch.hpp).  This engine has no
    // batch-window loop: the gap is measured from the last token emitted for a running request (window_done at
    // the two T emits), and `decoding` is the watchdog's own g_wd_busy - a request being served - so a held
    // loop is said only while there is something to stall.  The phase markers wrap the operations the audit
    // names as able to hold this loop: a snapshot's capture (push_snap), a conversation read back, an idle
    // conversation's set-aside.
    maya::program::BatchStallWatch stall_watch;
    stall_watch.decoding = [] { return g_wd_busy.load(); };

    // PC-measured auto-drafting decision when default_spec_k < 0
    DraftDecision cal_dec;
    if (has_mtp && default_spec_k < 0 && draft_measure) {
        cal_dec = calibrate_drafting(model, recalibrate_draft);
    } else if (has_mtp && default_spec_k < 0) {   // --drafting on: drafts by the auto rule's window, nothing measured
        cal_dec.use_mtp = true;
        cal_dec.use_lookup = false;
        std::fprintf(stderr, "ling draft-cal: not measured (--drafting on) mtp=1 base_k=%d max_k=%d\n", cal_dec.base_k,
                     cal_dec.max_k);
    } else {
        cal_dec.use_mtp = has_mtp && (default_spec_k > 0);
        cal_dec.use_lookup = (default_lookup != 0);
        cal_dec.base_k = std::max(1, default_spec_k);
        cal_dec.max_k = std::max(1, default_spec_k);
    }
    if (default_lookup == 0) cal_dec.use_lookup = false;
    else if (default_lookup == 1) cal_dec.use_lookup = true;

    const size_t cache_mib = (model.experts_vram() > 0 && model.vram_gb() > 0.0)
                                 ? (size_t) std::llround(model.vram_gb() * 1024.0)
                                 : 0u;
    const int vis_on = model.vision() != nullptr ? 1 : 0;
    const int vis_lend = (vis_on && std::strcmp(model.vision_room(), "tail") == 0) ? 1 : 0;
    const char* spec_str = cal_dec.use_mtp ? (cal_dec.use_lookup ? "mtp+lookup" : "mtp")
                                           : (cal_dec.use_lookup ? "lookup" : "off");

    std::printf("INFO engine=ling arch=bailingmoe3 engine_kind=ling model=Ling-3.2-air context=%d ctx=%d kv=%s "
                "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f dspark=0 mtp=%d spec=%s vision=%d vision_lend=%d "
                "experts=%zu vram_slots=%zu ram_slots=%zu ssd_slots=%zu expert_slots=%zu expert_cache_mib=%zu "
                "cpu_threads=%d pcie_share=%.2f\n",
                model.max_ctx(), model.max_ctx(), model.kv_q8() ? "q8" : "f16",
                model.vram_gb(), model.ram_gb(), model.ssd_gb(),
                (has_mtp && (default_spec_k != 0)) ? 1 : 0, spec_str, vis_on, vis_lend,
                model.experts_all(), model.experts_vram(), model.experts_ram(), model.experts_ssd(),
                model.experts_vram(), cache_mib, model.cpu_threads(), model.pcie_share());
    if (const ling::VisionGeo* vg = model.vision()) {
        std::printf("INFO vision=ling image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n",
                    vg->image_token, vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels,
                    vg->min_pixels, model.vision_room(), model.vision_room_bytes() >> 20);
    }
    // Restore points: in-memory rolling cache + disk persistence across restarts, in the default folder beside the
    // model unless --restore-dir named another (empty = memory only; see main).
    // Measured before READY: the READY line's words name what the cut lines below really keep.
    // The slot count budgets the KDA-only snapshot; the byte budget below budgets what a snapshot really holds,
    // MLA rows included (every push carries them once a restore folder exists, the default), so long prompts
    // cannot run the rolling cache past the headroom measured here - context not in use costs nothing.
    const size_t snap_bytes = model.kda_snapshot_bytes();
    const uint64_t avail_after = hy4::ram_available();
    const uint64_t total_ram = hy4::ram_total();
    const uint64_t snap_headroom = std::max<uint64_t>(4ULL << 30, total_ram / 10);
    uint64_t snap_budget = 0;   // bytes the whole cache may hold (0 = not measured: count cap only, the old way)
    size_t max_snaps = 0;
    if (snap_bytes > 0) {
        if (avail_after == 0) max_snaps = 2;
        else if (avail_after > snap_headroom) {
            snap_budget = std::min<uint64_t>((avail_after - snap_headroom) / 20, 2ULL << 30);
            max_snaps = std::min<size_t>((size_t) (snap_budget / snap_bytes), 24);
        }
    }
    // shared_ptr<const ...>: a background write job shares the snapshot it is writing (bl14), so evicting the
    // cache entry frees the cache's hold only - the snapshot lives until the job's write ends.
    std::deque<std::shared_ptr<const ling::Model::KdaSnapshot>> snaps;
    uint64_t snap_ram = 0;   // bytes of host RAM `snaps` pins (ling::sys::restore_snapshot_ram_bytes on *ptr)
    bool snap_budget_said = false;
    const std::string& rdir = model.opts().restore_dir;

    // READY: the words serve/server.py reads (serve/server.py:1684-1704), and this engine keeps each one.
    // `stop` ends the request in flight at its next step; `pause` (and `PAUSE keep`) ends it the same way and keeps
    // the conversation's state with what it wrote - a cut answer stands at the token reached (the decode has fed
    // every written token), a cut read stands at the deepest restore point prefix-matching it - so a fair slice or
    // a priority preemption continues where it left off; `keepread` says the same for a STOPped prompt read (the
    // DS4 word), and it is said only where restore points exist at all (memory slots or the disk folder): without
    // them a cut read starts over, so the word would lie.  `PAUSE keep`'s set-the-prompt-aside ask is what the
    // snapshot at every full read's end already is, so it needs no extra state here.
    // `multi=<n>` (--parallel, L9) says the engine answers n conversations at once: serve/server.py then sends
    // every GEN with rid=<id>, reads the request's own lines (T / PP / DONE / ERR <rid>), cuts one request with
    // STOP <rid> and pauses it with PAUSE <rid> [keep], and gives the FIFO n places (serve/server.py:1725).
    const int nconv = model.conv_count();
    std::string ready_word = "READY ";
    ready_word += std::to_string(model.max_ctx()) + " stop pause";
    if (nconv > 1) ready_word += " multi=" + std::to_string(nconv);
    if (max_snaps > 0 || !rdir.empty()) ready_word += " keepread";   // (the words above name what the cut keeps;
    std::printf("%s\n", ready_word.c_str());                         //  keepread only where restore points exist)
    std::fflush(stdout);
    maya::program::stall_watch_startup(stall_watch);   // (PLAN-nhs-other-engines: the detector says it is on, once)
    std::fprintf(stderr, "saguaro generate: maya-ling serve (GEN/GENI/VLEND/VRECLAIM/STOP/PAUSE/WRAP/QUIT)%s\n",
                 nconv > 1 ? " --parallel: GEN needs rid=<id>, lines tag <rid>, STOP/PAUSE <rid>" : "");

    ServeLines& in = *new ServeLines;
    in.multi.store(nconv > 1);   // (before start(): the reader routes control lines from its first line on)
    in.start();   // before the disk load: a first GEN must not wait for it (the reader only sets flags meanwhile)

    auto now_ms = []() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto is_eos = [&](int tok) -> bool { return c.is_stop_id(tok); };

    if (!rdir.empty()) {
        std::vector<ling::Model::KdaSnapshot> disk_snaps;
        std::vector<std::string> skipped;
        // (an interrupted save's .tmp: load_restore_dir purges it first, session_cap.hpp)
        (void) model.load_restore_disk(rdir, disk_snaps, &skipped);
        for (const auto& sline : skipped) std::fprintf(stderr, "%s\n", sline.c_str());
        for (auto& ds : disk_snaps) snap_ram += ling::sys::restore_snapshot_ram_bytes(ds);
        for (auto& ds : disk_snaps) snaps.push_back(std::make_shared<ling::Model::KdaSnapshot>(std::move(ds)));
        const uint64_t cap_b = model.restore_dir_cap_bytes();
        const std::string cap_s = cap_b == ling::sys::kRestoreCapNone ? std::string("0: none written")
                                  : cap_b == 0 ? std::string("auto: the disk decides")
                                               : std::to_string(cap_b >> 20) + " MiB";
        std::fprintf(stderr, "ling restore: disk restore points enabled at %s (cap %s under the disk's floor, loaded %zu)\n",
                     rdir.c_str(), cap_s.c_str(), snaps.size());
    }
    std::vector<int> live_tokens;
    std::vector<std::pair<int64_t, uint64_t>> live_pics;

    // The background disk writer (bl14): a persisting point's .lingrp write runs on this writer thread's queue
    // (include/maya/program/bg_writer.hpp, QFN's SessionDir writer's rules), never on the serve thread - the
    // follow-up request's first token does not wait for the write.  No held-bytes cap: a point over the RAM
    // budget is written then not kept today (its synchronous write holds it on the stack), and the job holds
    // the only reference to it until written, exactly as the plan asks; the queue's depth is what the cut
    // marks' push rate and the write speed decide, as QFN leaves it to the disk.
    //
    // ORDER (bl14 step 3), read before touching the restore folder's cap: this writer thread is the ONLY one
    // running enforce_restore_dir_cap (ling_restore.hpp) while serving - every .lingrp write goes through it,
    // and the save's cap pass (save_restore_file -> enforce_restore_dir_cap, twice: before and after the
    // rename) runs there and nowhere else.  The startup disk load above (load_restore_disk ->
    // load_restore_dir, whose own cap pass is the other enforce_restore_dir_cap caller) ran BEFORE this
    // writer existed - the two never overlap, and that ordering is what keeps the cap's delete-a-file pass
    // from racing a write's.  A later lazy-restore task (the Ling refresh's item 3) must claim / serialize
    // its reads through this same writer, not open a second one.
    // SAGUARO_LING_RESTORE_BG (bl14): 1 (the default) writes the points on the writer thread; 0 = the
    // synchronous write as before - the serve thread waits for the .lingrp write (push_snap's fallback).
    const char* rbg = std::getenv("SAGUARO_LING_RESTORE_BG");
    const bool restore_bg = rbg == nullptr || std::strcmp(rbg, "0") != 0;
    std::unique_ptr<maya::program::BgWriter> bgw;
    if (restore_bg && !rdir.empty()) {
        maya::program::BgWriter::Options bo;
        // (the write-behind delay, SAGUARO_TURN_SAVE_DELAY_S - 120 s by default: a point's write waits out the
        //  delay, so the drop-on-go-on below claims the queued writes of the points a conversation has gone
        //  past - the queue holds a conversation's newest point, not its whole history; =0 writes each point
        //  as soon as the writer gets to it)
        bo.delay_s = maya::program::turn_save_delay_s();
        bo.say = [](const std::string& m) { std::fprintf(stderr, "ling restore: %s\n", m.c_str()); };
        bgw = std::make_unique<maya::program::BgWriter>(std::move(bo));
        std::fprintf(stderr, "ling restore: disk writes run on the background writer (SAGUARO_LING_RESTORE_BG)\n");
    }
    // A submitted write's error text, by the job's key (the snapshot's file hash): the drained Result carries
    // no text, so the writer's write fn fills the slot it failed on and the serve thread reads it here.
    std::unordered_map<uint64_t, std::shared_ptr<std::string>> bg_errs;
    // The queued writes' points (the delay's drop-on-go-on): the snapshot's file hash -> the snapshot its
    // queued write would land.  A point queued under SAGUARO_TURN_SAVE_DELAY_S waits out the delay; when a
    // LONGER point of the same conversation is queued - its tokens a strict prefix of the new one and its
    // pictures matching over that prefix, deepest_prefix_snap's own rule - the conversation has gone on and
    // the older point is not needed (exit_save_snaps: "a longer point of the same conversation stands: that
    // one is its end") - so its queued write is claimed (dropped: the write never runs) and its RAM and error
    // slot come back.  Only a QUEUED write is claimed: claim on a running one waits for it to stop, and the
    // serve thread must not wait - the state is read under the writer's lock, so the window in which a point's
    // write starts between the check and the claim is the delay's own length wide, and its cost is one write
    // stopping (as IK2's unpark claim).  A point whose write ended leaves the map at its drain (bg_drain);
    // the map dies with the process.
    std::unordered_map<uint64_t, std::shared_ptr<ling::Model::KdaSnapshot>> queued_snaps;
    // The drained outcomes (bl14), on the serve thread: a failed write says so with today's message -
    // "ling restore: skipping save" - and a finished one just gives its error slot back.  A write the exit
    // dropped or a claim cancelled reports nothing (bg_writer.hpp: cancelled writes are silent).
    auto bg_drain = [&] {
        if (bgw == nullptr) return;
        std::vector<maya::program::BgWriter::Result> rs;
        bgw->drain_done(rs);
        for (const auto& r : rs) {
            bgw->forget(r.key);   // (drained: its "finished ok" mark is not kept for the engine's life)
            queued_snaps.erase(r.key);   // (its write ended: the point is no longer queued)
            std::string err;
            auto it = bg_errs.find(r.key);
            if (it != bg_errs.end()) {
                err = *it->second;
                bg_errs.erase(it);
            }
            if (r.ok) continue;
            std::fprintf(stderr, "ling restore: skipping save: %s\n",
                         err.empty() ? "the background write failed" : err.c_str());
        }
    };
    // Exit (bl14 step 4): every queued write goes out within 45 s and what is left is given up on - the
    // writer's say notes the drops ("what is on disk is what the last write left").  A fault exit (rc 3)
    // skips the flush and only drops: the engine is going down anyway.  The destructor then joins the
    // writer; a write already running ends at its next block - save_restore_file has no blocks, so it
    // finishes the snapshot it is on (bounded by one write's time) and the join is that short.
    auto bg_exit = [&](bool fault) {
        if (bgw == nullptr) return;
        if (fault) {
            bgw->drop_queued();
        } else {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
            if (!bgw->flush_until(deadline, "exit")) bgw->drop_queued();
        }
        bg_drain();   // (the writes the flush finished: their failures are said here too)
    };

    // The prefix rule (pics matching too) and the deepest-prefix scan both live in ling_restore.hpp now, unit-
    // tested without a model by tests/ling_unit_test.cpp: the same rule for the reuse loop below and for where
    // a cut read stands when its state is kept, deepest wins and a tie goes to the newest snapshot.

    // (A2: the engine's end - every conversation's newest restore point that lives only in RAM (an answer's end is
    //  kept there, push_snap(..., false)) written to the restore folder, so a restart continues it; the estimate said
    //  to the server first (include/maya/program/exit_save.hpp), which waits that long instead of its fixed 50 s)
    auto exit_save_snaps = [&]() {
        if (rdir.empty() || (snaps.empty() && (bgw == nullptr || bgw->held_bytes() == 0))) return;
        std::vector<std::shared_ptr<const ling::Model::KdaSnapshot>> todo;
        uint64_t est = bgw != nullptr ? bgw->held_bytes() : 0;   // (bl14: the writes still queued go first)
        for (size_t i = 0; i < snaps.size(); ++i) {
            const auto& sp = snaps[i];
            if (sp->mla_lat.empty() || sp->tokens.size() < 8) continue;
            bool extended = false;   // (a longer point of the same conversation stands: that one is its end)
            for (size_t j = 0; j < snaps.size() && !extended; ++j)
                extended = j != i && snaps[j]->tokens.size() > sp->tokens.size() &&
                           std::equal(sp->tokens.begin(), sp->tokens.end(), snaps[j]->tokens.begin());
            if (extended) continue;
            const uint64_t key = ling::sys::restore_snapshot_hash(*sp, model.restore_expect().key);
            if (bgw != nullptr && bgw->state(key) != maya::program::BgWriter::State::no &&
                bgw->state(key) != maya::program::BgWriter::State::yes)
                continue;   // (bl14: queued or being written by the writer - counted in its held bytes above)
            std::error_code ec;
            if (std::filesystem::exists(ling::sys::restore_point_path(rdir, key), ec))
                continue;   // (on disk already)
            todo.push_back(sp);
            est += ling::sys::restore_snapshot_ram_bytes(*sp);
        }
        if (todo.empty() && est == 0) return;
        maya::exit_save::Exit ex("ling restore", est, todo.size());
        if (bgw != nullptr) {   // (bl14: the queued writes within the estimate's deadline, the rest dropped)
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double>(ex.budget()));
            if (!bgw->flush_until(deadline, "exit")) bgw->drop_queued();
            bg_drain();
        }
        size_t n = 0;
        for (const auto& sp : todo) {
            if (!ex.time_left()) {
                ex.skipped();
                continue;
            }
            std::string serr;
            const maya::exit_save::Timed timed;
            if (model.save_restore_disk(*sp, rdir, serr)) {
                timed.done(ling::sys::restore_snapshot_ram_bytes(*sp));
                ++n;
            } else if (!serr.empty())
                std::fprintf(stderr, "ling restore: exit save skipped: %s\n", serr.c_str());
        }
        ex.finish(n);
    };
    auto push_snap = [&](const std::vector<int>& toks, const std::vector<std::pair<int64_t, uint64_t>>& pics,
                         bool persist_disk) {
        if (max_snaps == 0 || toks.size() < 8) return;
        for (const auto& s : snaps) {
            if (s->tokens.size() == toks.size() && s->tokens == toks && s->pics == pics) return;
        }
        // PLAN-nhs-other-engines: the snapshot's capture (save_kda_snapshot, the state out of the cards) - the
        // disk write goes to the BgWriter (SAGUARO_LING_RESTORE_BG); a refused submit's synchronous write and
        // the .lingrp fallback ride inside this scope
        maya::program::BatchStallPhase _stp(stall_watch, "a conversation set aside (the state copied out of the cards)");
        ling::Model::KdaSnapshot sp_val;
        model.save_kda_snapshot(sp_val, toks, pics, persist_disk || !rdir.empty());
        auto sp = std::make_shared<ling::Model::KdaSnapshot>(std::move(sp_val));
        const uint64_t nb = ling::sys::restore_snapshot_ram_bytes(*sp);
        if (persist_disk && !rdir.empty()) {
            // bl14: the write goes on the writer thread's queue, keyed by the file's own hash - the job shares
            // sp, so the cache below may evict this entry while the write runs (a snapshot over the RAM budget
            // is written then not kept, as today: the job then holds the only reference until written).  The
            // failure message rides the drained Result's key back to the serve thread (bg_drain below); a
            // refused submit (the held cap) writes synchronously, as before.
            const uint64_t key = ling::sys::restore_snapshot_hash(*sp, model.restore_expect().key);
            // evict-skip-saved: the folder already holds exactly this point - its file (the name is the
            // point's identity: the model key mixed with the tokens and the pictures' hashes, so the same
            // name is the same conversation's same state at the same length) or a write of it queued or
            // running in the writer: no second write, on this thread or the writer's - the exit save's own
            // check, on the main path.  The RAM cache takes the point below as today: the read path joins
            // RAM points only, so a point evicted from the cache and pushed again is worth keeping here
            // even though its file stands.
            bool stands = false;
            if (bgw != nullptr) {
                const auto st = bgw->state(key);
                stands = st != maya::program::BgWriter::State::no && st != maya::program::BgWriter::State::yes;
            }
            if (!stands) {
                std::error_code ec;
                stands = std::filesystem::exists(ling::sys::restore_point_path(rdir, key), ec);
            }
            if (stands) {
                std::fprintf(stderr, "ling restore: a point of %zu tokens is already saved at its length: no write\n",
                             toks.size());
            } else {
                bool queued = false;
                if (bgw != nullptr) {
                    auto serr = std::make_shared<std::string>();
                    ling::Model* const mp = &model;
                    maya::program::BgWriter::Job job;
                    job.key = key;
                    job.bytes = nb;
                    job.write = [sp, serr, mp, dir = rdir](const std::atomic<bool>& cancel) -> bool {
                        if (cancel.load(std::memory_order_relaxed)) return false;   // (claim / drop_queued asked it)
                        std::string err;
                        const maya::exit_save::Timed timed;   // (this run's write rate: the exit save's estimate)
                        if (!mp->save_restore_disk(*sp, dir, err)) {
                            *serr = err;
                            return false;
                        }
                        timed.done(ling::sys::restore_snapshot_ram_bytes(*sp));
                        return true;
                    };
                    queued = bgw->submit(std::move(job));
                    if (queued) {
                        bg_errs[key] = std::move(serr);
                        queued_snaps[key] = sp;
                        // (the drop-on-go-on: the queued points of this conversation the new one goes past are
                        //  claimed - dropped, their RAM and error slots back.  Tokens a strict prefix, pictures
                        //  matching over it: the conversation went on, and the shorter point is not its end
                        //  (deepest_prefix_snap's rule, exit_save_snaps' own).  A running or finished write is
                        //  left alone: its point is the conversation's.)
                        for (auto it = queued_snaps.begin(); it != queued_snaps.end();) {
                            const auto& old = it->second;
                            const bool past = old->tokens.size() < toks.size() &&
                                              std::equal(old->tokens.begin(), old->tokens.end(), toks.begin()) &&
                                              ling::sys::pics_match_prefix(old->pics, pics, old->tokens.size());
                            if (past && bgw->state(it->first) == maya::program::BgWriter::State::queued) {
                                bgw->claim(it->first);   // (queued: dropped - the write never runs)
                                bg_errs.erase(it->first);
                                it = queued_snaps.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                }
                if (!queued) {
                    std::string serr;
                    if (!model.save_restore_disk(*sp, rdir, serr) && !serr.empty()) {
                        std::fprintf(stderr, "ling restore: skipping save: %s\n", serr.c_str());
                    }
                }
            }
        }
        // The byte budget over the count: hold the cache within the measured headroom however deep its snapshots
        // go (the oldest give way first; a snapshot bigger than the whole budget is not held in memory at all -
        // it stays on disk where it was just written, and shallower points keep working).
        if (snap_budget > 0 && nb > snap_budget) {
            if (!snap_budget_said) {
                snap_budget_said = true;
                std::fprintf(stderr, "ling restore: a %zu MiB snapshot exceeds the %zu MiB RAM budget; "
                                     "the cache keeps its shallower points\n",
                             (size_t) (nb >> 20), (size_t) (snap_budget >> 20));
            }
            return;
        }
        while (snaps.size() >= max_snaps) {
            snap_ram -= ling::sys::restore_snapshot_ram_bytes(*snaps.front());
            snaps.pop_front();
        }
        while (snap_budget > 0 && !snaps.empty() && snap_ram + nb > snap_budget) {
            snap_ram -= ling::sys::restore_snapshot_ram_bytes(*snaps.front());
            snaps.pop_front();
        }
        snap_ram += nb;
        snaps.push_back(sp);
    };

    // ---- SEVERAL CONVERSATIONS AT ONCE (--parallel <n>: READY ... multi=<n>) ------------------------------
    // (L9; maya-ds4's multi serve is the model, src/ds4/ds4_main.cpp:2213). GEN lines carry rid=<id> and every
    // line a request causes carries it after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid>
    // ...); STOP <rid> ends that request and PAUSE <rid> [keep] cuts it as a STOP does with the state kept; a
    // bare STOP / PAUSE reaches every one. Each request runs in one of the n conversations the model holds: its
    // own span of the elastic K/V reservation (its drafter pair too), its own KDA states and hidden ring, its
    // own CUDA graphs and rope level - so switching is a pointer swap and a rope-level write, no cache row ever
    // moves, and a conversation stands exactly where its last piece or token left it. The loop's turns: a piece
    // of every reading prompt (a piece is one segment of the cut grid, ending where a prefill() segment ends -
    // a committed state, the same boundary a kept cut read resumes at), then one decode step per answering
    // request (its own drafter round, alone, exactly as the one-conversation path). A queued line outranks
    // another turn, so a STOP or a short GEN lands between two pieces and no long read holds every answer.
    // A waiting request binds the idle conversation whose state its prompt reuses the most, else an empty one,
    // else the least recently used (whose conversation is set aside first, as a solo run's is when a new prompt
    // shares no prefix). Solo (--parallel 1) never enters here; the loop after this block is what it ran before.
    if (nconv > 1) {
        const size_t read_piece = [] {
            const char* v = std::getenv("SAGUARO_LING_READ_PIECE");
            const int x = v != nullptr ? std::atoi(v) : 0;
            return (size_t) (x > 0 ? x : 4096);
        }();
        std::fprintf(stderr, "saguaro ling serve --parallel: %d conversations at once, prompt reads cut every "
                             "%zu tokens (SAGUARO_LING_READ_PIECE)\n", nconv, read_piece);

        struct Act {
            ServeReq r;
            int conv = -1;
            bool reading = true;
            bool done = false;
            size_t reused = 0, cur_pos = 0, cut_i = 0;
            std::vector<size_t> cuts;
            std::vector<std::pair<int64_t, uint64_t>> pics;
            std::vector<CliPic> cli_pics;              // (read at admit, encoded once under its bind)
            double t0 = 0, t1 = 0, read_ms = 0, pass_t0 = 0;
            std::atomic<bool> cut{false};              // (armed by STOP <rid> / PAUSE <rid>, the reader's thread)
            int produced = 0, pos = 0, max_new = 0, cur_tok = 0;
            const char* finish = "length";
            std::mt19937_64 rng{1};
            bool in_think = false;
            bool req_mtp = false, req_lookup = false, use_spec = false, auto_spec = false;
            int base_k = 1, max_k_lim = 1;
            float f0 = 0.25f, cum_cut = 0.0f;
            int streak = 0, sp_pause = 0, wait_p = 16;
            double acc_ema = 0.65;
            unsigned long long d_off = 0, d_acc = 0, d_rounds = 0;
            double draft_ms_tot = 0.0, verify_ms_tot = 0.0;
            ling::TierStats st0;
            std::vector<int> drafts;
            std::vector<float> confs;
        };
        struct ConvSlot {
            long long rid = -1;                        // (the request inside it now, -1: idle)
            std::vector<int> tokens;                   // (what its state holds: the prompt read, + what it wrote)
            std::vector<std::pair<int64_t, uint64_t>> pics;
            unsigned long long used = 0;               // (the least-recently-used clock)
        };
        std::vector<ConvSlot> slots((size_t) nconv);
        std::vector<std::unique_ptr<Act>> acts;
        std::deque<std::string> waiting;               // (GEN lines no free conversation yet)
        unsigned long long use_clock = 0;
        uint64_t req_counter = 0;
        std::vector<float> h_logits((size_t) c.vocab);
        std::vector<float> h_wlogits((size_t) ling::Model::kMaxWin * (size_t) c.vocab);

        auto emit_stat = [&](const Act& a) {           // (the solo STAT line: engine-wide counters, per-request figures)
            const double dms = now_ms() - a.t1;
            const ling::TierStats st = model.stats();
            const unsigned long long dp = st.picks - a.st0.picks;
            const unsigned long long dh = st.vram_hits - a.st0.vram_hits;
            const unsigned long long dram = st.ram_fetch - a.st0.ram_fetch;
            const unsigned long long dssd = st.ssd_fetch - a.st0.ssd_fetch;
            const unsigned long long dpro = st.admitted - a.st0.admitted;
            const double per_tok = a.produced > 0 ? 1.0 / (double) a.produced : 0.0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.2f disk=%.2f promo=%.2f "
                        "vram_used=%zu vram_slots=%zu ram_used=%zu ram_slots=%zu ssd_slots=%zu "
                        "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f kv_gb=%.3f "
                        "draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%.1f verify_ms=%.1f "
                        "vision_room=%s graphs=%llu launches=%llu\n",
                        dms > 0.0 ? 1000.0 * (double) a.produced / dms : 0.0,
                        a.produced > 0 ? dms / (double) a.produced : 0.0,
                        dp > 0 ? (double) dh / (double) dp : 1.0,
                        (double) dram * per_tok, (double) dssd * per_tok, (double) dpro * per_tok,
                        model.experts_vram(), model.experts_vram(), model.experts_ram(), model.experts_ram(),
                        model.experts_ssd(), model.vram_gb(), model.ram_gb(), model.ssd_gb(), model.kv_gb(),
                        a.d_rounds, a.d_acc, a.d_off, a.draft_ms_tot, a.verify_ms_tot,
                        model.vision_room(), st.graph_captures, st.launches_per_tok);
            std::fflush(stdout);
        };
        auto emit_token = [&](Act& a, int tok) -> bool {
            std::printf("T %lld %d\n", a.r.rid, tok);
            stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
            std::fflush(stdout);
            ++a.produced;
            beat("decode");
            if (is_eos(tok)) { a.finish = "stop"; return false; }
            if (a.in_think && tok == a.r.think_end) a.in_think = false;
            if ((a.produced & 7) == 0) emit_stat(a);
            if (a.cut.load() || g_sig_quit.load()) { a.finish = "cancel"; return false; }
            return a.produced < a.max_new;
        };
        auto sample_one = [&](Act& a, const float* dev_lg, const std::vector<int>& hist) -> int {
            const ServeReq& r = a.r;
            if (r.temperature <= 0.0f && !has_penalties(r)) return model.argmax_logits(dev_lg);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            const auto dist = build_target_dist(h_logits.data(), c.vocab, r, hist);
            return draw_from_dist(dist, a.rng);
        };
        auto release_conv = [&](Act& a) {              // (its conversation free for the next request)
            slots[(size_t) a.conv].rid = -1;
            slots[(size_t) a.conv].used = ++use_clock;
            in.forget(a.r.rid);
            a.done = true;
        };
        auto finish_act = [&](Act& a) {
            const double t2 = now_ms();
            if (a.produced > 0 && (a.produced & 7) != 0) emit_stat(a);
            const ling::TierStats st1 = model.stats();
            const unsigned long long dh = st1.vram_hits - a.st0.vram_hits;
            const unsigned long long dp = st1.picks - a.st0.picks;
            ConvSlot& cv = slots[(size_t) a.conv];
            if (a.produced > 0) push_snap(cv.tokens, cv.pics, false);
            std::printf("DONE %lld %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu\n", a.r.rid, a.produced,
                        a.r.ids.size(), a.read_ms, t2 - a.t1, a.finish, a.d_acc, a.d_off, a.reused, dh, dp);
            std::fflush(stdout);
            bool kp = false;
            if (in.paused(a.r.rid, kp) && std::strcmp(a.finish, "cancel") == 0)
                std::fprintf(stderr, "ling pause: request %lld: answer cut at %d written tokens; the conversation "
                                     "stands at %zu\n", a.r.rid, a.produced, cv.tokens.size());
            // (as solo's answer keeps its state: the conversation stands with everything the decode fed - the
            //  next turn of this chat reuses it live, and where restore points exist it is a point too)
            release_conv(a);
        };
        auto cancel_read = [&](Act& a) {
            // (the read is cut where it stands: DONE first, as solo's keep branch says it)
            std::printf("DONE %lld 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", a.r.rid, a.r.ids.size(),
                        a.read_ms, a.reused);
            std::fflush(stdout);
            ConvSlot& cv = slots[(size_t) a.conv];
            // keepread / PAUSE, per request: the conversation stands at the deepest restore point prefix-matching
            // this prompt - the piece ends this read pushed, or an earlier turn's - so the same prompt next
            // re-reads only the rest; a cut before the first point has nothing to stand on and goes back clean.
            const int keep_si = ling::sys::deepest_prefix_snap(snaps, a.r.ids, a.pics);
            bool kept = false;
            if (keep_si >= 0) {
                try {
                    beat("restore");
                    model.conv_bind(a.conv);           // (the restore writes the BOUND conversation's rows)
                    // PLAN-nhs-other-engines: the restore's rows into the model - here, on the loop
                    maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");
                    model.restore_kda_snapshot(*snaps[(size_t) keep_si]);
                    cv.tokens = snaps[(size_t) keep_si]->tokens;
                    cv.pics = snaps[(size_t) keep_si]->pics;
                    kept = true;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ling pause: request %lld: the restore point at %zu tokens did not "
                                         "restore (%s); the read goes back\n", a.r.rid,
                                 snaps[(size_t) keep_si]->tokens.size(), e.what());
                }
            }
            if (!kept) {
                cv.tokens.clear();
                cv.pics.clear();
                model.conv_bind(a.conv);
                model.reset();
            }
            bool kp = false;
            if (in.paused(a.r.rid, kp) && kept)
                std::fprintf(stderr, "ling pause: request %lld: read cut; the conversation stands at its %zu-of-%zu "
                                     "restore point\n", a.r.rid, cv.tokens.size(), a.r.ids.size());
            else if (in.paused(a.r.rid, kp) && keep_si < 0)
                std::fprintf(stderr, "ling pause: request %lld: read cut before its first restore point; the read "
                                     "goes back\n", a.r.rid);
            release_conv(a);
        };
        auto start_answer = [&](Act& a, const float* logits) {
            a.reading = false;
            a.t1 = now_ms();
            a.st0 = model.stats();
            const ServeReq& r = a.r;
            ConvSlot& cv = slots[(size_t) a.conv];
            cv.tokens = r.ids;
            cv.pics = a.pics;
            push_snap(cv.tokens, cv.pics, !rdir.empty());
            a.pos = (int) r.ids.size();
            a.max_new = std::min(r.max_new > 0 ? r.max_new : model.max_ctx(),
                                 std::max(0, model.max_ctx() - (int) r.ids.size() - 1));
            const int eff_spec = (r.spec == -2) ? default_spec_k : r.spec;
            a.req_mtp = has_mtp && !has_penalties(r) &&
                        ((eff_spec > 0) || (eff_spec < 0 && cal_dec.use_mtp));
            a.req_lookup = !has_penalties(r) && !model.opts().repeatable &&
                           ((r.suffix_draft >= 0) ? (r.suffix_draft != 0) : (cal_dec.use_lookup && eff_spec != 0));
            a.use_spec = a.req_mtp || a.req_lookup;
            a.auto_spec = (eff_spec < 0);
            a.base_k = a.auto_spec ? cal_dec.base_k : (eff_spec > 0 ? eff_spec : 2);
            a.max_k_lim = a.auto_spec ? cal_dec.max_k : (eff_spec > 0 ? eff_spec : 3);
            a.f0 = a.auto_spec ? 0.25f : 0.0f;
            a.cum_cut = r.spec_cum >= 0.0f ? r.spec_cum : default_cum;
            a.in_think = (r.think_budget > 0 && r.think_end >= 0);
            if (a.max_new <= 0) { a.finish = "length"; finish_act(a); return; }
            // (the first token is sampled NOW, under this conversation's bind: the logits buffer is the card's
            //  one and the next conversation's step would overwrite it)
            a.cur_tok = sample_one(a, logits, cv.tokens);
            if (!emit_token(a, a.cur_tok)) finish_act(a);
        };
        // PLAN-pa10: the live read beat (the RHB line the server parses for QFN) from read_turn's prefill callback
        maya::program::ReadBeat read_beat;
        auto read_turn = [&](Act& a) -> int {         // 0 its turn continues, 1 the request ended, 3 GPU fault
            ConvSlot& cv = slots[(size_t) a.conv];
            if (a.cut.load() || g_sig_quit.load()) { cancel_read(a); return 1; }
            while (a.cut_i < a.cuts.size() && a.cuts[(size_t) a.cut_i] <= a.cur_pos) ++a.cut_i;
            if (a.cut_i >= a.cuts.size()) { cancel_read(a); return 1; }   // (cannot stand: the last cut is the end)
            const size_t seg_end = a.cuts[(size_t) a.cut_i];
            const int seg_n = (int) (seg_end - a.cur_pos);
            if (seg_n <= 0) { a.cut_i++; return 0; }
            model.conv_bind(a.conv);
            beat("prefill");
            // PLAN-nhs-other-engines: one read segment's prefill - the others' decode steps run between the
            // segments, so a segment that holds the loop past the bar is named
            maya::program::BatchStallPhase _stp(stall_watch, "a prompt read's segment");
            a.pass_t0 = now_ms();
            const float* logits = nullptr;
            // (int-134: the live beat within the segment - the stages' layers tick, read_layers.hpp)
            maya::program::read_layers::Beats seg_beats(read_beat, a.r.rid, (int64_t) a.reused, (int64_t) a.r.ids.size(),
                                                        (int64_t) model.cfg().n_layers,
                                                        [&] { return a.read_ms + (now_ms() - a.pass_t0); });
            seg_beats.chunk_end((int64_t) a.cur_pos);   // (this segment starts there)
            try {
                logits = model.prefill(
                    a.r.ids.data() + a.cur_pos, seg_n, (int) a.cur_pos, nullptr,
                    [&](int done_rel, int /*tot_rel*/) -> bool {
                        beat("prefill");
                        const double ms = a.read_ms + (now_ms() - a.pass_t0);
                        const size_t done_abs = a.cur_pos + (size_t) done_rel;
                        const size_t tot_new = done_abs - a.reused;
                        // (new_read= / read_ms=, QFN's meaning: the read's own tokens from where it started and
                        //  its own running time - the waits between its pieces are out, DS4's multi clock)
                        std::printf("PP %lld %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", a.r.rid, done_abs,
                                    a.r.ids.size(), ms, ms > 0.0 ? 1000.0 * (double) tot_new / ms : 0.0,
                                    a.reused, tot_new, ms);
                        std::fflush(stdout);
                        // (PLAN-pa10: the live beat - this callback runs while the segment's prefill runs; the
                        //  helper's rate limit keeps it to ~four a second per rid, the belt keeps done= from
                        //  walking back on a repeated figure)
                        read_beat.beat(a.r.rid, (long long) tot_new, (long long) (a.r.ids.size() - a.reused),
                                       (long long) a.reused, ms);
                        return !(a.cut.load() || g_sig_quit.load());
                    },
                    &a.cut);
                a.read_ms += now_ms() - a.pass_t0;
            } catch (const ling::GpuFaultError& e) {
                std::printf("ERR %lld %s\nDONE %lld 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", a.r.rid, e.what(),
                            a.r.rid, a.r.ids.size(), a.read_ms + (now_ms() - a.pass_t0), a.reused);
                std::fflush(stdout);
                a.done = true;
                return 3;
            } catch (const ling::RouteError& e) {
                std::printf("ERR %lld route error: %s\nDONE %lld 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", a.r.rid,
                            e.what(), a.r.rid, a.r.ids.size(), a.read_ms, a.reused);
                std::fflush(stdout);
                cv.tokens.clear();
                cv.pics.clear();
                model.conv_bind(a.conv);
                model.reset();
                release_conv(a);
                return 1;
            } catch (const std::exception& e) {
                std::printf("ERR %lld prefill failed: %s\nDONE %lld 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", a.r.rid,
                            e.what(), a.r.rid, a.r.ids.size(), a.read_ms, a.reused);
                std::fflush(stdout);
                cv.tokens.clear();
                cv.pics.clear();
                model.conv_bind(a.conv);
                model.reset();
                release_conv(a);
                return 1;
            }
            if (a.cut.load() || g_sig_quit.load() || logits == nullptr) { cancel_read(a); return 1; }
            a.cur_pos = seg_end;
            ++a.cut_i;
            if (seg_end < a.r.ids.size()) {
                // the piece ends at a committed state (a prefill segment's end): save the restore point there,
                // exactly as the solo cut marks do, and hand the card to the next conversation
                std::vector<int> pref(a.r.ids.begin(), a.r.ids.begin() + (ptrdiff_t) seg_end);
                std::vector<std::pair<int64_t, uint64_t>> pref_pics;
                for (const auto& pp : a.pics) if ((size_t) pp.first < seg_end) pref_pics.push_back(pp);
                const bool persist_it = (seg_end == a.r.shared_mark || seg_end == a.r.tail_mark ||
                                         (seg_end % 16384 == 0) ||
                                         std::find(a.r.marks.begin(), a.r.marks.end(), seg_end) != a.r.marks.end());
                push_snap(pref, pref_pics, persist_it);
                cv.tokens = std::move(pref);
                cv.pics = std::move(pref_pics);
                // (the final PP figure of this piece rides the next line; the read's last piece ends the read)
                return 0;
            }
            start_answer(a, logits);
            return a.done ? 1 : 0;
        };
        auto decode_round = [&](Act& a) -> int {       // one token or one drafter round: 0 / 1 ended / 3 GPU fault
            ConvSlot& cv = slots[(size_t) a.conv];
            const ServeReq& r = a.r;
            model.conv_bind(a.conv);
            if (a.pos >= model.max_ctx() - 1) { a.finish = "length"; finish_act(a); return 1; }
            try {
                if (a.in_think && (a.produced >= r.think_budget || in.wrap.load())) {
                    a.cur_tok = r.think_end;
                    a.in_think = false;
                    in.wrap.store(false);
                    if (!emit_token(a, a.cur_tok)) { finish_act(a); return 1; }
                    if (a.pos >= model.max_ctx() - 1) { a.finish = "length"; finish_act(a); return 1; }
                }
                if (!a.use_spec) {
                    const float* logits = model.step(a.cur_tok, a.pos++);
                    cv.tokens.push_back(a.cur_tok);
                    a.cur_tok = sample_one(a, logits, cv.tokens);
                    if (!emit_token(a, a.cur_tok)) { finish_act(a); return 1; }
                    return 0;
                }
                // (the drafter's round, this conversation alone: its own MTP state, ring and graph set - the
                //  same answers as alone, DS4's per-request rounds in the multi loop)
                const int rem = std::min(a.max_new - a.produced, model.max_ctx() - 1 - a.pos);
                const int think_rem = a.in_think ? std::max(0, (int) (r.think_budget - a.produced)) : rem;
                const int cap_k = std::min({ling::Model::kMaxWin - 1, rem - 1, std::max(0, think_rem - 1)});
                a.drafts.clear();
                const double td0 = now_ms();
                if (cap_k > 0 && a.req_lookup) {
                    std::vector<int> hist_plus = cv.tokens;
                    hist_plus.push_back(a.cur_tok);
                    suffix_draft(hist_plus, cap_k, a.drafts);
                }
                if (a.drafts.empty() && cap_k > 0 && a.req_mtp) {
                    int want_k = a.base_k;
                    if (a.auto_spec) {
                        if (a.sp_pause > 0) { --a.sp_pause; want_k = 0; }
                        else want_k = std::min(a.max_k_lim, a.base_k + (a.streak >= 2 ? 1 : 0));
                    }
                    want_k = std::min(want_k, cap_k);
                    if (want_k > 0) {
                        model.mtp_draft(a.cur_tok, a.pos, want_k, default_floor, a.drafts, a.confs, a.f0, a.cum_cut);
                    }
                }
                a.draft_ms_tot += now_ms() - td0;
                const int K = (int) a.drafts.size();
                if (K == 0) {
                    const float* logits = model.step(a.cur_tok, a.pos++);
                    cv.tokens.push_back(a.cur_tok);
                    a.cur_tok = sample_one(a, logits, cv.tokens);
                    if (!emit_token(a, a.cur_tok)) { finish_act(a); return 1; }
                    return 0;
                }
                int win_toks[ling::Model::kMaxWin];
                win_toks[0] = a.cur_tok;
                for (int i = 0; i < K; ++i) win_toks[1 + i] = a.drafts[(size_t) i];
                const int W = 1 + K;
                const double tv0 = now_ms();
                const float* wlogits = model.step_window(win_toks, W, a.pos);
                int kept = 0;
                int bonus_tok = 0;
                if (r.temperature <= 0.0f) {
                    int pred[ling::Model::kMaxWin];
                    model.argmax_rows(wlogits, W, pred);
                    while (kept < K && pred[kept] == a.drafts[(size_t) kept]) ++kept;
                    bonus_tok = pred[kept];
                } else {
                    cudaSetDevice(model.output_dev());
                    cudaMemcpyAsync(h_wlogits.data(), wlogits, (size_t) W * (size_t) c.vocab * sizeof(float),
                                    cudaMemcpyDeviceToHost, model.output_stream());
                    cudaStreamSynchronize(model.output_stream());
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    bool rejected = false;
                    for (int i = 0; i < K; ++i) {
                        const auto dist =
                            build_target_dist(h_wlogits.data() + (size_t) i * c.vocab, c.vocab, r, cv.tokens);
                        double pd = 0.0;
                        for (const auto& kv : dist) {
                            if (kv.first == a.drafts[(size_t) i]) { pd = kv.second; break; }
                        }
                        if (u01(a.rng) < pd) {
                            ++kept;
                        } else {
                            bonus_tok = draw_from_dist(dist, a.rng, a.drafts[(size_t) i]);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        const auto dist =
                            build_target_dist(h_wlogits.data() + (size_t) K * c.vocab, c.vocab, r, cv.tokens);
                        bonus_tok = draw_from_dist(dist, a.rng);
                    }
                }
                a.verify_ms_tot += now_ms() - tv0;
                const int n_accept = 1 + kept;
                model.commit_window(n_accept, W, a.pos, win_toks);
                for (int t = 0; t < n_accept; ++t) cv.tokens.push_back(win_toks[t]);
                a.pos += n_accept;
                a.d_off += (unsigned long long) K;
                a.d_acc += (unsigned long long) kept;
                ++a.d_rounds;
                if (a.auto_spec && a.req_mtp) {
                    a.streak = (kept == K) ? (a.streak + 1) : 0;
                    const double step_rate = (double) kept / (double) K;
                    a.acc_ema = 0.85 * a.acc_ema + 0.15 * step_rate;
                    if (a.acc_ema < 0.25) {
                        a.sp_pause = a.wait_p;
                        a.wait_p = std::min(a.wait_p * 2, 128);
                        a.acc_ema = 0.55;
                    } else if (kept > 0) {
                        a.wait_p = 16;
                    }
                }
                for (int i = 0; i < kept; ++i) {
                    if (!emit_token(a, a.drafts[(size_t) i])) { finish_act(a); return 1; }
                }
                a.cur_tok = bonus_tok;
                if (!emit_token(a, a.cur_tok)) { finish_act(a); return 1; }
                return 0;
            } catch (const ling::GpuFaultError& e) {
                std::printf("ERR %lld %s\nDONE %lld %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n", a.r.rid, e.what(),
                            a.r.rid, a.produced, a.r.ids.size(), a.read_ms, now_ms() - a.t1, a.d_acc, a.d_off,
                            a.reused);
                std::fflush(stdout);
                a.done = true;
                return 3;
            } catch (const ling::RouteError& e) {
                std::printf("ERR %lld route error: %s\nDONE %lld %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                            a.r.rid, e.what(), a.r.rid, a.produced, a.r.ids.size(), a.read_ms, now_ms() - a.t1,
                            a.d_acc, a.d_off, a.reused);
                std::fflush(stdout);
                cv.tokens.clear();
                cv.pics.clear();
                model.conv_bind(a.conv);
                model.reset();
                release_conv(a);
                return 1;
            } catch (const std::exception& e) {
                std::printf("ERR %lld decode failed: %s\nDONE %lld %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                            a.r.rid, e.what(), a.r.rid, a.produced, a.r.ids.size(), a.read_ms, now_ms() - a.t1,
                            a.d_acc, a.d_off, a.reused);
                std::fflush(stdout);
                cv.tokens.clear();
                cv.pics.clear();
                model.conv_bind(a.conv);
                model.reset();
                release_conv(a);
                return 1;
            }
        };
        // (the rule lives in ling_conv_pick.hpp, unit-tested by tests/ling_unit_test.cpp: the idle conversation
        //  whose state the prompt reuses the most, else an empty one, else the least recently used; the choice
        //  says WHY it picked - a reuse keeps the slot's state, an empty/LRU slot is set aside by the caller)
        auto pick_conv = [&](const ServeReq& r,
                             const std::vector<std::pair<int64_t, uint64_t>>& sig) -> ling::pick::Choice {
            std::vector<ling::pick::Slot> views((size_t) nconv);
            for (int s = 0; s < nconv; ++s) {
                const ConvSlot& cv = slots[(size_t) s];
                views[(size_t) s] = ling::pick::Slot{cv.rid >= 0, &cv.tokens, &cv.pics, cv.used};
            }
            return ling::pick::pick_conv(views, r.ids, sig);
        };
        // 0: admitted or refused (the caller answered it), 1: no conversation free (the caller queues it),
        // 3: a GPU fault - the engine ends and a fresh one starts, as solo's fault path
        auto admit = [&](const std::string& line) -> int {
            ServeReq r;
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!parse_serve_gen(line, r) || (geni && r.file.empty())) {
                std::printf("ERR %lld bad GEN syntax\nDONE %lld 0 0 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.rid);
                std::fflush(stdout);
                return 0;
            }
            if (r.rid <= 0) {
                std::fprintf(stderr, "ling parallel: a GEN without rid=<id> cannot join --parallel %d: refused\n",
                             nconv);
                std::printf("ERR 0 --parallel needs rid=<id> on every GEN\n");
                std::fflush(stdout);
                return 0;
            }
            auto refuse = [&](const std::string& msg) {
                std::printf("ERR %lld %s\nDONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, msg.c_str(), r.rid,
                            r.ids.size());
                std::fflush(stdout);
                return 0;
            };
            if ((int) r.ids.size() >= model.max_ctx())
                return refuse("prompt length " + std::to_string(r.ids.size()) + " exceeds max context " +
                              std::to_string(model.max_ctx()));
            for (size_t idx = 0; idx < r.ids.size(); ++idx) {
                if (r.ids[idx] < 0 || r.ids[idx] >= c.vocab)
                    return refuse("token id " + std::to_string(r.ids[idx]) + " at index " + std::to_string(idx) +
                                  " out of range [0, " + std::to_string(c.vocab) + ")");
            }
            std::vector<CliPic> cli_pics;
            std::vector<std::pair<int64_t, uint64_t>> sig;
            if (!r.file.empty()) {
                beat("vision_read");
                std::string err;
                if (!read_mmi1_file(r.file, cli_pics, err, /*restrict_temp=*/true)) return refuse(err);
                sig.reserve(cli_pics.size());
                for (const auto& q : cli_pics) sig.push_back({q.start, q.hash});
            }
            const ling::pick::Choice pk = pick_conv(r, sig);
            const int pick = pk.slot;
            if (pick < 0) return 1;                    // (every conversation holds a live request: wait a turn)
            ConvSlot& cv = slots[(size_t) pick];
            // (the set-aside depends on WHY the slot was picked, not merely on it being idle and non-empty: a slot
            //  the rule chose as a REUSE keeps its state - that is this chat's next turn reading on from its own
            //  conversation - and only the empty / least-recently-used picks stand their turns aside)
            if (!pk.reuse && !cv.tokens.empty()) {
                // the LRU conversation is set aside: its held turns stop being the live state the next prompt
                // continues from (its restore points, where they exist, keep answering it)
                std::fprintf(stderr, "ling parallel: conversation %d (%zu tokens of its last chat) set aside for "
                                     "rid %lld\n", pick, cv.tokens.size(), r.rid);
                cv.tokens.clear();
                cv.pics.clear();
            }
            auto up = std::make_unique<Act>();
            Act& a = *up;
            a.r = r;
            a.conv = pick;
            a.pics = sig;
            a.t0 = now_ms();
            const unsigned long long sd = r.seed != 0 ? r.seed : 0x9E3779B97F4A7C15ull * (++req_counter);
            a.rng.seed(sd);
            a.cli_pics = std::move(cli_pics);
            cv.rid = r.rid;
            cv.used = ++use_clock;
            acts.push_back(std::move(up));
            in.arm(r.rid, &a.cut);
            {   // (a STOP / PAUSE that landed between the line's parse and the arm: the lists saw it, take it now)
                bool kq = false;
                if (in.stopped(r.rid) || in.paused(r.rid, kq)) a.cut.store(true);
            }
            beat("parse");
            model.conv_bind(pick);
            // reuse: the conversation's own state first (a chat's next turn landing back on its slot), then the
            // shared restore points, then clean - solo's rule, per conversation (the one deepest-prefix rule,
            // ling_restore.hpp).  kv-priority: the reuse path trusts cv.tokens as standing in the device rows, so
            // it is refused for any conversation whose trunk backing the relief walk dropped (kv_drop_conv records
            // the eviction) - that conversation falls to the restore / reset below, which re-back and re-write the
            // rows before the read starts.
            if (!cv.tokens.empty() && cv.tokens.size() < r.ids.size() &&
                std::equal(cv.tokens.begin(), cv.tokens.end(), r.ids.begin()) &&
                ling::sys::pics_match_prefix(cv.pics, a.pics, cv.tokens.size()) &&
                !model.kv_conv_evicted(pick)) {
                a.reused = cv.tokens.size();           // (its state stands in its own buffers: nothing to restore)
            } else {
                const int best_snap = ling::sys::deepest_prefix_snap(snaps, r.ids, a.pics);
                if (best_snap >= 0) {
                    beat("restore");
                    try {
                        // PLAN-nhs-other-engines: the restore's rows into the model - here, on the loop
                        maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");
                        model.restore_kda_snapshot(*snaps[(size_t) best_snap]);
                    } catch (const ling::GpuFaultError& e) {
                        std::printf("ERR %lld %s\nDONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", a.r.rid, e.what(),
                                    a.r.rid, a.r.ids.size());
                        std::fflush(stdout);
                        release_conv(a);
                        return 3;
                    } catch (const std::exception& e) {
                        std::printf("ERR %lld restore failed: %s\nDONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                                    a.r.rid, e.what(), a.r.rid, a.r.ids.size());
                        std::fflush(stdout);
                        cv.tokens.clear();
                        cv.pics.clear();
                        model.conv_bind(pick);
                        model.reset();
                        release_conv(a);
                        return 0;
                    }
                    a.reused = snaps[(size_t) best_snap]->tokens.size();
                    cv.tokens = snaps[(size_t) best_snap]->tokens;
                    cv.pics = snaps[(size_t) best_snap]->pics;
                } else {
                    model.reset();
                    a.reused = 0;
                }
            }
            // (kv-priority: the fallback above re-backed and re-wrote the rows - the snapshot restore writes them,
            //  the reset stands the state at 0 for the prefill to write from - so the host-side token state stands
            //  in the device rows again and the eviction is cleared for every GPU the span touched)
            model.kv_conv_clear_evicted(pick);
            // (the read starts where the state stands: prefill() never resets the KDA state for its pos0, it only
            //  advances it by the tokens it is handed, so the caller must stand the state at pos0 first - solo's
            //  `cur_pos = reused` does exactly that. Starting the first piece at 0 while reused > 0 would feed
            //  the already-processed prefix a second time through the recurrent state, and would wrap the PP
            //  line's tot_new below `reused`; the cut grid below is built against the base for the same reason)
            a.cur_pos = a.reused;
            std::vector<ling::Model::Image> mimgs;
            if (!a.cli_pics.empty()) {
                beat("vision_encode");
                std::string err;
                bool vis_ok = true;
                for (const auto& q : a.cli_pics) {
                    if ((size_t) q.start >= a.reused) {
                        ling::Model::Image im;
                        im.start = q.start;
                        im.width = q.width;
                        im.height = q.height;
                        if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, err)) {
                            vis_ok = false;
                            break;
                        }
                        mimgs.push_back(std::move(im));
                    }
                }
                if (!vis_ok) {
                    std::printf("ERR %lld %s\nDONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", a.r.rid, err.c_str(),
                                a.r.rid, a.r.ids.size());
                    std::fflush(stdout);
                    cv.tokens.clear();
                    cv.pics.clear();
                    model.conv_bind(pick);
                    model.reset();
                    release_conv(a);
                    return 0;
                }
            }
            a.cli_pics.clear();
            a.cli_pics.shrink_to_fit();                // (the raw RGB is done with once the rows are encoded)
            // (REPLACES the bound conversation's picture list with this request's, empty included, exactly as
            //  solo does every request: a plain GEN landing on a conversation whose earlier turn carried
            //  pictures must not keep those rows standing in its bound state)
            model.set_images(std::move(mimgs));
            // the cut grid: solo's restore marks (shared start / tail / every 16K) plus the read-piece line, so
            // every piece ends at a committed state and between two of its pieces every other conversation gets
            a.cuts.clear();
            const size_t reused0 = a.reused;
            auto add_cut = [&](size_t cpos) {
                if (cpos > reused0 && cpos < r.ids.size()) a.cuts.push_back(cpos);
            };
            if (r.shared_mark > 0) add_cut(r.shared_mark);
            if (r.tail_mark > 0) add_cut(r.tail_mark);
            for (size_t mk : r.marks) add_cut(mk);
            for (size_t ck = 16384; ck < r.ids.size(); ck += 16384) add_cut(ck);
            for (size_t ck = read_piece; ck < r.ids.size(); ck += read_piece) add_cut(ck);
            std::sort(a.cuts.begin(), a.cuts.end());
            a.cuts.erase(std::unique(a.cuts.begin(), a.cuts.end()), a.cuts.end());
            a.cuts.push_back(r.ids.size());
            return 0;
        };
        auto erase_done = [&] {
            size_t w = 0;
            for (size_t i = 0; i < acts.size(); ++i) {
                if (!acts[i]->done) {
                    if (w != i) acts[w] = std::move(acts[i]);
                    ++w;
                }
            }
            acts.resize(w);
        };
        // (the rid=<id> a GEN line carries, read without parsing the token list: ServeLines' pending set keeps a
        //  STOP/PAUSE <rid> for a queued request while its line waits, and lets go of one for a request that is
        //  gone; -1: the line names no request, admit refuses it for that)
        auto rid_of_line = [](const std::string& l) -> long long {
            const size_t p = l.find(" rid=");
            if (p == std::string::npos) return -1;
            const long long v = std::strtoll(l.c_str() + p + 5, nullptr, 10);
            return v > 0 ? v : -1;
        };
        // (the queued GEN lines a shutdown leaves behind never see a conversation: answer each where it sits with
        //  the refusal pair admit's refuse gives - serve/server.py drains every caller's queue for its DONE
        //  (serve/server.py:2694-2717) and would otherwise wait DRAIN_S for a line that never comes and then say
        //  "the engine did not say it had ended")
        auto refuse_queued = [&](const std::string& wl) {
            ServeReq r;
            const bool geni = wl.rfind("GENI ", 0) == 0;
            if (!parse_serve_gen(wl, r) || (geni && r.file.empty())) {
                std::printf("ERR %lld bad GEN syntax\nDONE %lld 0 0 0.0 0.0 cancel 0 0 0 0 0\n", r.rid, r.rid);
                std::fflush(stdout);
                return;
            }
            if (r.rid <= 0) {   // (the same answer admit gives a GEN without rid=<id>: nothing to track, no DONE)
                std::printf("ERR 0 --parallel needs rid=<id> on every GEN\n");
                std::fflush(stdout);
                return;
            }
            std::printf("ERR %lld the engine is shutting down\nDONE %lld 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", r.rid,
                        r.rid, r.ids.size());
            std::fflush(stdout);
        };
        // (every queued line, with its pending mark released: the request it waits for is never coming)
        auto drain_waiting_refused = [&] {
            while (!waiting.empty()) {
                const std::string wl = waiting.front();
                waiting.pop_front();
                const long long pr = rid_of_line(wl);
                if (pr > 0) in.unmark_pending(pr);
                refuse_queued(wl);
            }
        };
        bool quit_seen = false;   // (QUIT: stop every request, drain their DONEs, then end - the server reads them)
        auto handle_line = [&](const std::string& l) -> int {   // 0 ok, 3 GPU fault (admit's restore)
            if (l == "QUIT") {
                // (serve/server.py's close() writes a bare STOP then QUIT and reads the DONEs before it waits for
                //  the process - so QUIT stops every request (the STOP already armed their cuts) and the loop keeps
                //  turning until each has written its DONE, rather than leaving mid-air like a signal would.  The
                //  GEN lines still queued get their ERR + DONE cancel at the loop's top, not a conversation)
                quit_seen = true;
                in.stop_all_and_arm();
                return 0;
            }
            if (l == "VLEND") {
                maya::program::BatchStallPhase _stp(stall_watch, "the vision encoder's lend");   // (PLAN-nhs-other-engines)
                size_t mib = 0;
                std::string verr;
                if (model.vlend(mib, verr)) std::printf("VLENT %zu\n", mib);
                else std::printf("ERR %s\n", verr.c_str());
                std::fflush(stdout);
                return 0;
            }
            if (l == "VRECLAIM") {
                maya::program::BatchStallPhase _stp(stall_watch, "the vision encoder's reclaim");   // (PLAN-nhs-other-engines)
                std::string verr;
                if (model.vreclaim(verr)) std::printf("VRECLAIMED\n");
                else std::printf("ERR %s\n", verr.c_str());
                std::fflush(stdout);
                return 0;
            }
            if (l.rfind("GEN ", 0) == 0 || l.rfind("GENI ", 0) == 0) {
                // (the rid stands as pending from the moment the loop takes the line: a STOP/PAUSE <rid> that
                //  lands while the GEN waits behind a full set of conversations is a request that exists; the
                //  admit's arm takes the name over, the queue keeps it until its admit runs)
                const long long pr = rid_of_line(l);
                if (pr > 0) in.mark_pending(pr);
                if (!waiting.empty()) { waiting.push_back(l); return 0; }   // (arrival order behind the queue)
                const int ar = admit(l);
                if (ar == 1) waiting.push_back(l);
                else if (pr > 0) in.unmark_pending(pr);   // (admitted (cut_flags holds it now) or refused)
                return ar == 3 ? 3 : 0;
            }
            std::printf("ERR unsupported command '%s'\n", l.substr(0, l.find(' ')).c_str());
            std::fflush(stdout);
            return 0;
        };

        int rc = 0;
        std::string mline;
        while (!g_sig_quit.load()) {
            bg_drain();   // (bl14: the finished background writes' outcomes, said on the serve thread)
            size_t guard = 0;
            std::string l;
            while (guard++ < 64 && in.next_now(l)) {   // (a queued STOP / PAUSE / GEN outranks another turn)
                const int hr = handle_line(l);
                if (hr == 3) { rc = 3; break; }
                if (g_sig_quit.load()) break;
            }
            if (rc == 3 || g_sig_quit.load()) break;
            if (quit_seen || in.closing()) {
                // (QUIT, or a bare STOP: the GEN lines still queued behind the live ones never get a
                //  conversation - answer each with its ERR + DONE cancel pair now, so every caller's drain
                //  finds the line it waits for - and the engine ends once every request has written its DONE.
                //  The live requests see their cuts (STOP <rid> armed them, a bare STOP every one) and write
                //  their own DONEs on the turns between here and the break)
                drain_waiting_refused();
                if (acts.empty()) break;               // (every request had its turn and wrote its DONE)
            }
            bool progress = false;
            for (size_t i = 0; i < acts.size(); ++i) { // answers: one step (its own round) every live request
                Act& a = *acts[i];
                if (a.done || a.reading) continue;
                const int rr = decode_round(a);
                progress = true;
                if (rr == 3) { rc = 3; break; }
            }
            if (rc == 3) break;
            erase_done();
            for (size_t i = 0; i < acts.size(); ++i) { // reads: one piece each between the answers' steps
                Act& a = *acts[i];
                if (a.done || !a.reading) continue;
                const int rr = read_turn(a);
                progress = true;
                if (rr == 3) { rc = 3; break; }
            }
            if (rc == 3) break;
            erase_done();
            while (!waiting.empty()) {                 // the conversations the finished left go to the queue
                const long long pr = rid_of_line(waiting.front());   // (its pending mark goes when its admit ran:
                const int ar = admit(waiting.front());               //  admitted (cut_flags) or refused)
                if (ar == 3) { waiting.pop_front(); if (pr > 0) in.unmark_pending(pr); rc = 3; break; }
                if (ar == 1) break;                    // (still none free: the queue waits, arrival order)
                waiting.pop_front();
                if (pr > 0) in.unmark_pending(pr);
                progress = true;
            }
            if (rc == 3) break;
            g_wd_busy.store(!acts.empty());
            if (progress) continue;
            if (!in.next(mline)) break;                // (nothing running: wait for the next line, idle-cheap)
            const int hr = handle_line(mline);
            if (hr == 3) { rc = 3; break; }
        }
        g_wd_busy.store(false);
        exit_save_snaps();
        bg_exit(rc != 0);   // (bl14 step 4: the multi QUIT / bare STOP's end - flush the queued writes, note the drops)
        return rc;
    }

    std::vector<float> h_logits((size_t) c.vocab);
    std::vector<float> h_wlogits((size_t) ling::Model::kMaxWin * (size_t) c.vocab);
    uint64_t req_counter = 0;
    std::string line;

    while (!g_sig_quit.load() && in.next(line)) {
        bg_drain();   // (bl14: the finished background writes' outcomes, said on the serve thread)
        if (line == "QUIT") break;
        if (line == "VLEND") {
            maya::program::BatchStallPhase _stp(stall_watch, "the vision encoder's lend");   // (PLAN-nhs-other-engines)
            size_t mib = 0;
            std::string verr;
            if (model.vlend(mib, verr)) std::printf("VLENT %zu\n", mib);
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "VRECLAIM") {
            maya::program::BatchStallPhase _stp(stall_watch, "the vision encoder's reclaim");   // (PLAN-nhs-other-engines)
            std::string verr;
            if (model.vreclaim(verr)) std::printf("VRECLAIMED\n");
            else std::printf("ERR %s\n", verr.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR unsupported command '%s'\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        in.stop.store(false);
        in.wrap.store(false);
        in.pause.store(false);
        in.pause_keep.store(false);
        g_wd_busy.store(true);
        beat("parse");

        ServeReq r;
        if (!parse_serve_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            std::printf("ERR bad GEN syntax\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        if ((int) r.ids.size() >= model.max_ctx()) {
            std::printf("ERR prompt length %zu exceeds max context %d\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                        r.ids.size(), model.max_ctx(), r.ids.size());
            std::fflush(stdout);
            g_wd_busy.store(false);
            continue;
        }
        {
            int bad_pos = -1, bad_id = 0;
            for (size_t idx = 0; idx < r.ids.size(); ++idx) {
                if (r.ids[idx] < 0 || r.ids[idx] >= c.vocab) {
                    bad_pos = (int) idx;
                    bad_id = r.ids[idx];
                    break;
                }
            }
            if (bad_pos >= 0) {
                std::printf("ERR token id %d at index %d out of range [0, %d)\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n",
                            bad_id, bad_pos, c.vocab, r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
        }

        std::vector<CliPic> cli_pics;
        std::vector<std::pair<int64_t, uint64_t>> req_pic_sig;
        if (!r.file.empty()) {
            beat("vision_read");
            std::string err;
            if (!read_mmi1_file(r.file, cli_pics, err, /*restrict_temp=*/true)) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                g_wd_busy.store(false);
                continue;
            }
            req_pic_sig.reserve(cli_pics.size());
            for (const auto& q : cli_pics) req_pic_sig.push_back({q.start, q.hash});
        }

        const double t0 = now_ms();
        size_t reused = 0;
        const bool can_reuse_live =
            !live_tokens.empty() && live_tokens.size() < r.ids.size() &&
            std::equal(live_tokens.begin(), live_tokens.end(), r.ids.begin()) &&
            ling::sys::pics_match_prefix(live_pics, req_pic_sig, live_tokens.size());
        if (can_reuse_live) {
            reused = live_tokens.size();
        } else {
            const int best_snap = ling::sys::deepest_prefix_snap(snaps, r.ids, req_pic_sig);
            if (best_snap >= 0) {
                beat("restore");
                // the restore's refusals (a > ctx_train snapshot on a yarn-less start, a span the elastic
                // reservation cannot back) end the request here, not the serve loop: same ERR + DONE cancel
                // and recovery the prefill's catch below gives, or the engine would die on a refused snapshot
                try {
                    // PLAN-nhs-other-engines: the restore's rows into the model - here, on the loop
                    maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");
                    model.restore_kda_snapshot(*snaps[(size_t) best_snap]);
                } catch (const ling::GpuFaultError& e) {
                    std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
                    std::fflush(stdout);
                    g_wd_busy.store(false);
                    bg_exit(true);   // (bl14 review N1: this fault exit drops the queued writes too, bounded)
                    return 3;
                } catch (const std::exception& e) {
                    std::printf("ERR restore failed: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(),
                                r.ids.size());
                    std::fflush(stdout);
                    live_tokens.clear();
                    live_pics.clear();
                    model.reset();
                    g_wd_busy.store(false);
                    continue;
                }
                reused = snaps[(size_t) best_snap]->tokens.size();
            } else {
                model.reset();
                reused = 0;
            }
        }

        std::vector<ling::Model::Image> mimgs;
        if (!cli_pics.empty()) {
            beat("vision_encode");
            std::string err;
            bool vis_ok = true;
            for (const auto& q : cli_pics) {
                if ((size_t) q.start >= reused) {
                    ling::Model::Image im;
                    im.start = q.start;
                    im.width = q.width;
                    im.height = q.height;
                    if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, err)) {
                        vis_ok = false;
                        break;
                    }
                    mimgs.push_back(std::move(im));
                }
            }
            if (!vis_ok) {
                std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", err.c_str(), r.ids.size());
                std::fflush(stdout);
                live_tokens.clear();
                live_pics.clear();
                g_wd_busy.store(false);
                continue;
            }
        }
        model.set_images(std::move(mimgs));

        // Build restore-point cut positions within the unread part of the prompt:
        // shared start (system+tools), explicit marks, last user turn (tail), and every 16K tokens.
        std::vector<size_t> cuts;
        auto add_cut = [&](size_t cpos) {
            if (cpos > reused && cpos < r.ids.size()) cuts.push_back(cpos);
        };
        if (r.shared_mark > 0) add_cut(r.shared_mark);
        if (r.tail_mark > 0) add_cut(r.tail_mark);
        for (size_t mk : r.marks) add_cut(mk);
        for (size_t ck = 16384; ck < r.ids.size(); ck += 16384) add_cut(ck);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        cuts.push_back(r.ids.size());

        bool cancelled = false;
        bool fatal_gpu = false;
        const float* logits = nullptr;
        size_t cur_pos = reused;
        // PLAN-pa10: the live read beat (the RHB line the server parses for QFN) from this read's prefill callback
        maya::program::ReadBeat read_beat;
        // (int-134: the live beat within a block - the stages' layers tick, read_layers.hpp)
        maya::program::read_layers::Beats layer_beats(read_beat, 0, (int64_t) reused, (int64_t) r.ids.size(),
                                                      (int64_t) model.cfg().n_layers, [&] { return now_ms() - t0; });
        try {
            for (size_t seg_end : cuts) {
                const int seg_n = (int) (seg_end - cur_pos);
                if (seg_n <= 0) continue;
                beat("prefill");
                logits = model.prefill(
                    r.ids.data() + cur_pos, seg_n, (int) cur_pos, nullptr, [&](int done_rel, int /*tot_rel*/) -> bool {
                        beat("prefill");
                        const double ms = now_ms() - t0;
                        const size_t done_abs = cur_pos + (size_t) done_rel;
                        const size_t tot_new = done_abs - reused;
                        // (parity 1, as QFN's PP lines: new_read= this read's tokens from where it started (its reused
                        //  base never counts) and read_ms= the time it has actually run - appended key=value, an old
                        //  server reads the positional fields exactly as before; the solo read runs in one pass from
                        //  its t0, so its own clock is the line's ms, as maya-mm3's solo reads say it)
                        std::printf("PP %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", done_abs, r.ids.size(), ms,
                                    ms > 0.0 ? 1000.0 * (double) tot_new / ms : 0.0, reused, tot_new, ms);
                        std::fflush(stdout);
                        // (PLAN-pa10: the live beat - this callback runs while the segment's prefill runs; the
                        //  helper's rate limit keeps it to ~four a second, the belt keeps done= from walking back)
                        read_beat.beat(0, (long long) tot_new, (long long) (r.ids.size() - reused),
                                       (long long) reused, ms);
                        if (in.stop.load() || g_sig_quit.load()) {
                            cancelled = true;
                            return false;
                        }
                        return true;
                    },
                    &in.stop);
                if (in.stop.load() || g_sig_quit.load() || logits == nullptr) {
                    cancelled = true;
                    break;
                }
                cur_pos = seg_end;
                if (seg_end < r.ids.size()) {
                    // Save intermediate restore point (shared start / last user turn / every 16K), persisted to disk if configured
                    std::vector<int> pref(r.ids.begin(), r.ids.begin() + (ptrdiff_t) seg_end);
                    std::vector<std::pair<int64_t, uint64_t>> pref_pics;
                    for (const auto& pp : req_pic_sig) if ((size_t) pp.first < seg_end) pref_pics.push_back(pp);
                    const bool persist_it = (seg_end == r.shared_mark || seg_end == r.tail_mark || (seg_end % 16384 == 0) ||
                                             std::find(r.marks.begin(), r.marks.end(), seg_end) != r.marks.end());
                    push_snap(pref, pref_pics, persist_it);
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            fatal_gpu = true;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR prefill failed: %s\nDONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", e.what(), r.ids.size());
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }
        if (fatal_gpu) {
            g_wd_busy.store(false);
            bg_exit(true);   // (bl14 step 4: a fault exit drops the queued writes, noting them)
            return 3;
        }
        const double t1 = now_ms();
        const double prompt_ms = t1 - t0;
        if (cancelled || logits == nullptr) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), prompt_ms, reused);
            std::fflush(stdout);
            // keepread / PAUSE (serve/server.py keeps a cut read on an engine saying these words): the read is cut
            // where it stands and the conversation stays at the deepest restore point prefix-matching this prompt
            // - the snapshots pushed at this read's cut marks (shared start / last user turn / every 16K) or an
            // earlier turn's - so the same prompt next re-reads only the rest.  A read cut before its first restore
            // point has nothing to stand on: as before, the live conversation and the model go back clean.
            const int keep_si = ling::sys::deepest_prefix_snap(snaps, r.ids, req_pic_sig);
            bool kept = false;
            if (keep_si >= 0) {
                try {
                    const ling::Model::KdaSnapshot& sp = *snaps[(size_t) keep_si];
                    beat("restore");
                    // PLAN-nhs-other-engines: the restore's rows into the model - here, on the loop
                    maya::program::BatchStallPhase _stp(stall_watch, "a conversation read back into its cache");
                    model.restore_kda_snapshot(sp);
                    live_tokens = sp.tokens;
                    live_pics = sp.pics;
                    kept = true;
                } catch (const std::exception& e) {
                    // (the same request-only rule as the prefill's catch: a snapshot that will not restore says so
                    // and the read goes back clean - the serve loop stands, as it did before the keep existed)
                    std::fprintf(stderr, "ling pause: the restore point at %zu tokens did not restore (%s); "
                                         "the read goes back\n", snaps[(size_t) keep_si]->tokens.size(), e.what());
                }
            }
            if (!kept) {
                live_tokens.clear();
                live_pics.clear();
                model.reset();
            }
            if (in.pause.load() && kept) {
                std::fprintf(stderr, "ling pause: read cut; the conversation stands at its %zu-of-%zu restore point\n",
                             live_tokens.size(), r.ids.size());
            } else if (in.pause.load() && keep_si < 0) {
                std::fprintf(stderr, "ling pause: read cut before its first restore point; the read goes back\n");
            }
            g_wd_busy.store(false);
            continue;
        }

        // Emit guaranteed final PP line (with the read's own new_read= / read_ms=, QFN's meaning: the solo read
        // runs in one pass from its t0, so its own clock is the line's ms; appended key=value, the positional
        // fields are what an old server reads)
        std::printf("PP %zu %zu %.1f %.1f %zu new_read=%zu read_ms=%.1f\n", r.ids.size(), r.ids.size(), prompt_ms,
                    prompt_ms > 0.0 ? 1000.0 * (double) (r.ids.size() - reused) / prompt_ms : 0.0, reused,
                    r.ids.size() - reused, prompt_ms);
        std::fflush(stdout);

        live_tokens = r.ids;
        live_pics = req_pic_sig;
        push_snap(live_tokens, live_pics, !rdir.empty());

        const ling::TierStats st0 = model.stats();
        ++req_counter;
        std::mt19937_64 rng(r.seed != 0 ? r.seed : (0x9E3779B97F4A7C15ull * req_counter));

        const int max_new = std::min(r.max_new > 0 ? r.max_new : model.max_ctx(),
                                     std::max(0, model.max_ctx() - (int) r.ids.size() - 1));
        const int eff_spec = (r.spec == -2) ? default_spec_k : r.spec;
        const bool req_mtp = has_mtp && !has_penalties(r) &&
                             ((eff_spec > 0) || (eff_spec < 0 && cal_dec.use_mtp));
        const bool req_lookup = !has_penalties(r) && !model.opts().repeatable &&
                                ((r.suffix_draft >= 0) ? (r.suffix_draft != 0) : (cal_dec.use_lookup && eff_spec != 0));
        const bool use_spec = req_mtp || req_lookup;
        const bool auto_spec = (eff_spec < 0);
        const int base_k = auto_spec ? cal_dec.base_k : (eff_spec > 0 ? eff_spec : 2);
        const int max_k_lim = auto_spec ? cal_dec.max_k : (eff_spec > 0 ? eff_spec : 3);
        const float f0 = auto_spec ? 0.25f : 0.0f;
        const float cum_cut = r.spec_cum >= 0.0f ? r.spec_cum : default_cum;

        auto fetch_row = [&](const float* dev_lg) {
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
        };
        auto sample_one = [&](const float* dev_lg, const std::vector<int>& hist) -> int {
            if (r.temperature <= 0.0f && !has_penalties(r)) return model.argmax_logits(dev_lg);
            fetch_row(dev_lg);
            const auto dist = build_target_dist(h_logits.data(), c.vocab, r, hist);
            return draw_from_dist(dist, rng);
        };

        int produced = 0;
        int pos = (int) r.ids.size();
        const char* finish = "length";
        unsigned long long d_off = 0, d_acc = 0, d_rounds = 0;
        double draft_ms_tot = 0.0, verify_ms_tot = 0.0;
        bool in_think = (r.think_budget > 0 && r.think_end >= 0);

        auto emit_stat = [&]() {
            const double dms = now_ms() - t1;
            const ling::TierStats st = model.stats();
            const unsigned long long dp = st.picks - st0.picks;
            const unsigned long long dh = st.vram_hits - st0.vram_hits;
            const unsigned long long dram = st.ram_fetch - st0.ram_fetch;
            const unsigned long long dssd = st.ssd_fetch - st0.ssd_fetch;
            const unsigned long long dpro = st.admitted - st0.admitted;
            const double per_tok = produced > 0 ? 1.0 / (double) produced : 0.0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f ram_fetch=%.2f disk=%.2f promo=%.2f "
                        "vram_used=%zu vram_slots=%zu ram_used=%zu ram_slots=%zu ssd_slots=%zu "
                        "vram_gb=%.2f ram_gb=%.2f ssd_gb=%.2f kv_gb=%.3f "
                        "draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%.1f verify_ms=%.1f "
                        "vision_room=%s graphs=%llu launches=%llu\n",
                        dms > 0.0 ? 1000.0 * (double) produced / dms : 0.0,
                        produced > 0 ? dms / (double) produced : 0.0,
                        dp > 0 ? (double) dh / (double) dp : 1.0,
                        (double) dram * per_tok, (double) dssd * per_tok, (double) dpro * per_tok,
                        model.experts_vram(), model.experts_vram(), model.experts_ram(), model.experts_ram(),
                        model.experts_ssd(), model.vram_gb(), model.ram_gb(), model.ssd_gb(), model.kv_gb(),
                        d_rounds, d_acc, d_off, draft_ms_tot, verify_ms_tot,
                        model.vision_room(), st.graph_captures, st.launches_per_tok);
            std::fflush(stdout);
        };

        auto emit_token = [&](int tok) -> bool {
            std::printf("T %d\n", tok);
            stall_watch.window_done(std::chrono::steady_clock::now());   // (PLAN-nhs-other-engines: a token went out - the gap resets)
            std::fflush(stdout);
            ++produced;
            beat("decode");
            if (is_eos(tok)) {
                finish = "stop";
                return false;
            }
            if (in_think && tok == r.think_end) in_think = false;
            if ((produced & 7) == 0) emit_stat();
            if (in.stop.load() || g_sig_quit.load()) {
                finish = "cancel";
                return false;
            }
            return produced < max_new;
        };

        try {
            if (max_new > 0) {
                int cur_tok = sample_one(logits, live_tokens);
                bool alive = emit_token(cur_tok);

                if (!use_spec) {
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        logits = model.step(cur_tok, pos++);
                        live_tokens.push_back(cur_tok);
                        cur_tok = sample_one(logits, live_tokens);
                        alive = emit_token(cur_tok);
                    }
                } else {
                    int streak = 0, pause = 0, wait_p = 16;
                    double acc_ema = 0.65;
                    std::vector<int> drafts;
                    std::vector<float> confs;
                    while (alive && pos < model.max_ctx() - 1) {
                        if (in_think && (produced >= r.think_budget || in.wrap.load())) {
                            cur_tok = r.think_end;
                            in_think = false;
                            in.wrap.store(false);
                            alive = emit_token(cur_tok);
                            if (!alive) break;
                        }
                        const int rem = std::min(max_new - produced, model.max_ctx() - 1 - pos);
                        const int think_rem = in_think ? std::max(0, (int) (r.think_budget - produced)) : rem;
                        const int cap_k = std::min({ling::Model::kMaxWin - 1, rem - 1, std::max(0, think_rem - 1)});

                        drafts.clear();
                        const double td0 = now_ms();
                        if (cap_k > 0 && req_lookup) {
                            // Try prompt lookup first (zero-cost suffix match for copy/edit prompts)
                            std::vector<int> hist_plus = live_tokens;
                            hist_plus.push_back(cur_tok);
                            suffix_draft(hist_plus, cap_k, drafts);
                        }
                        if (drafts.empty() && cap_k > 0 && req_mtp) {
                            int want_k = base_k;
                            if (auto_spec) {
                                if (pause > 0) { --pause; want_k = 0; }
                                else want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                            }
                            want_k = std::min(want_k, cap_k);
                            if (want_k > 0) {
                                model.mtp_draft(cur_tok, pos, want_k, default_floor, drafts, confs, f0, cum_cut);
                            }
                        }
                        draft_ms_tot += now_ms() - td0;

                        const int K = (int) drafts.size();
                        if (K == 0) {
                            logits = model.step(cur_tok, pos++);
                            live_tokens.push_back(cur_tok);
                            cur_tok = sample_one(logits, live_tokens);
                            alive = emit_token(cur_tok);
                            continue;
                        }
                        int win_toks[ling::Model::kMaxWin];
                        win_toks[0] = cur_tok;
                        for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                        const int W = 1 + K;
                        const double tv0 = now_ms();
                        const float* wlogits = model.step_window(win_toks, W, pos);

                        int kept = 0;
                        int bonus_tok = 0;
                        if (r.temperature <= 0.0f) {
                            int pred[ling::Model::kMaxWin];
                            model.argmax_rows(wlogits, W, pred);
                            while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                            bonus_tok = pred[kept];
                        } else {
                            // Exact lossless rejection sampling for deterministic drafter q(x)=delta(x, d):
                            // accept d with prob p(d); else draw from p(x | x != d).
                            cudaSetDevice(model.output_dev());
                            cudaMemcpyAsync(h_wlogits.data(), wlogits, (size_t) W * (size_t) c.vocab * sizeof(float),
                                            cudaMemcpyDeviceToHost, model.output_stream());
                            cudaStreamSynchronize(model.output_stream());
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            bool rejected = false;
                            for (int i = 0; i < K; ++i) {
                                const auto dist =
                                    build_target_dist(h_wlogits.data() + (size_t) i * c.vocab, c.vocab, r, live_tokens);
                                double pd = 0.0;
                                for (const auto& kv : dist) {
                                    if (kv.first == drafts[(size_t) i]) { pd = kv.second; break; }
                                }
                                if (u01(rng) < pd) {
                                    ++kept;
                                } else {
                                    bonus_tok = draw_from_dist(dist, rng, drafts[(size_t) i]);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected) {
                                const auto dist =
                                    build_target_dist(h_wlogits.data() + (size_t) K * c.vocab, c.vocab, r, live_tokens);
                                bonus_tok = draw_from_dist(dist, rng);
                            }
                        }
                        verify_ms_tot += now_ms() - tv0;

                        const int n_accept = 1 + kept;
                        model.commit_window(n_accept, W, pos, win_toks);
                        for (int t = 0; t < n_accept; ++t) live_tokens.push_back(win_toks[t]);
                        pos += n_accept;
                        d_off += (unsigned long long) K;
                        d_acc += (unsigned long long) kept;
                        ++d_rounds;

                        if (auto_spec && req_mtp) {
                            streak = (kept == K) ? (streak + 1) : 0;
                            const double step_rate = (double) kept / (double) K;
                            acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                            if (acc_ema < 0.25) {
                                pause = wait_p;
                                wait_p = std::min(wait_p * 2, 128);
                                acc_ema = 0.55;
                            } else if (kept > 0) {
                                wait_p = 16;
                            }
                        }

                        for (int i = 0; i < kept && alive; ++i) alive = emit_token(drafts[(size_t) i]);
                        if (!alive) break;
                        cur_tok = bonus_tok;
                        alive = emit_token(cur_tok);
                    }
                }
            }
        } catch (const ling::GpuFaultError& e) {
            std::printf("ERR %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            g_wd_busy.store(false);
            bg_exit(true);   // (bl14 step 4: a fault exit drops the queued writes, noting them)
            return 3;
        } catch (const ling::RouteError& e) {
            std::printf("ERR route error: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        } catch (const std::exception& e) {
            std::printf("ERR decode failed: %s\nDONE %d %zu %.1f %.1f cancel %llu %llu %zu 0 0\n",
                        e.what(), produced, r.ids.size(), prompt_ms, now_ms() - t1, d_acc, d_off, reused);
            std::fflush(stdout);
            live_tokens.clear();
            live_pics.clear();
            model.reset();
            g_wd_busy.store(false);
            continue;
        }

        if (produced > 0 && (produced & 7) != 0) emit_stat();
        push_snap(live_tokens, live_pics, false);

        const double decode_ms = now_ms() - t1;
        const ling::TierStats st1 = model.stats();
        const unsigned long long dh = st1.vram_hits - st0.vram_hits;
        const unsigned long long dp = st1.picks - st0.picks;
        std::fprintf(stderr, "ling stat: decode %.2f ms/tok (%.2f t/s) prompt %.1f ms\n",
                     produced > 0 ? decode_ms / (double) produced : 0.0,
                     decode_ms > 0.0 ? 1000.0 * (double) produced / decode_ms : 0.0, prompt_ms);
        std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %zu %llu %llu\n", produced, r.ids.size(), prompt_ms, decode_ms,
                    finish, d_acc, d_off, reused, dh, dp);
        std::fflush(stdout);
        // PAUSE on the answer side: the request ended where the cut landed and the conversation stands with what it
        // wrote - the model holds the state, live_tokens names it (the prompt plus every token the decode fed; the
        // push_snap above also kept a restore point there, where restore points exist) - as a plain STOP cut did
        if (in.pause.load() && std::strcmp(finish, "cancel") == 0)
            std::fprintf(stderr, "ling pause: answer cut at %d written tokens; the conversation stands at %zu\n",
                         produced, live_tokens.size());
        g_wd_busy.store(false);
    }
    exit_save_snaps();
    bg_exit(false);   // (bl14 step 4: the solo loop's end - flush the queued writes, note the drops)
    return 0;
}

}  // namespace

// The command line's short form (--help prints it to stdout; a wrong argument prints it to stderr after the reason)
static void print_usage(FILE* f) {
    std::fprintf(f,
                 "maya-ling --gguf MODEL.gguf [--prompt-ids ids.txt | --prompt text [--tokenize-bin PATH]] [--serve]\n"
                 "          [--n-predict N] [--ctx|--max-context N] [--prefill-chunk N] [--prefill-block N] [--no-ep] [--gpus 0[,1]] [--layer-split N0,N1[,...]] [--tp [auto|H0,H1]]\n"
                 "          [--offload auto|gpu|mix|cpu] [--mix-k-gpu N] [--kv fp16|q8]\n"
                 "          [--expert-vram-gib F] [--pin-ram-gib F] [--no-graph] [--no-cache-warm]\n"
                 "          [--temp F] [--top-k N] [--top-p F] [--seed N] [--print-text] [--no-stop]\n"
                 "          [--mtp] [--mtp-check] [--spec-k 0|1|2|3|auto] [--drafting auto|on|off] [--draft-floor F]\n"
                  "          [--cpu-threads N] [--mmproj PATH] [--image PATH | --mmi1 PATH] [--vision-dump-emb PATH]\n"
                  "          [--parallel N (--serve: N conversations at once on the elastic context cache)]\n"
                  "(docs/LING.md: setting it up and its options)\n");
}

int main(int argc, char** argv) {
    // a fatal signal prints the stack to the engine log before the default action: the shared handler every other
    // engine installs (include/maya/platform/fatal_trace.hpp), at main's start like src/ds4/ds4_main.cpp:4575,
    // before the model loads; the serve loop's SIGINT/SIGTERM handler and the stall watchdog stay as they were
    maya::platform::install_fatal_trace();
#ifndef SAGUARO_BUILD_STAMP
#define SAGUARO_BUILD_STAMP "unknown"
#endif
    // The engine's first load line: the build stamp it was compiled from (PLAN-build-stamp-1310) - the digest
    // saguaro.py's build hashed this tree with, written to build/<target>.stamp and shown in /health; --update
    // rebuilds the engine from a clean build dir when the tree's stamp is not this one.  "unknown": no saguaro.py.
    std::fprintf(stderr, "saguaro: build stamp %s\n", SAGUARO_BUILD_STAMP);
    std::string gguf, ids_file, prompt, tok_bin = "llama-tokenize";
    ling::Options opt;
    int n_predict = 0;
    float temp = 0.0f, top_p = 0.95f;
    int top_k = 40;
    unsigned seed = 42;
    bool print_text = false, no_stop = false, mtp_check = false, serve_mode = false;
    bool restore_dir_named = false;   // the command named --restore-dir (its empty value too: that one means OFF)
    int spec_k = 0;           // 0=off, 1..3=fixed max drafts, -1=auto
    bool draft_measure = true;   // spec_k -1: measured at the first start (--drafting auto), or used as is (on)
    int lookup_mode = -1;     // -1=auto (on where wins), 0=off, 1=on
    float draft_floor = 0.50f;
    float draft_cum = 0.25f;
    bool bench_lane = false;
    std::string dump_decode_logits;
    std::string mmi1_file, image_file, vision_dump_emb;

    // (a wrong argument: the reason and the usage, exit code 2 - it used to be thrown outside main's try block, which
    // ended the program in abort(), 0xC0000409 on Windows)
    try {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(stdout);
            return 0;
        }
        auto val = [&](const char* name) -> std::string {
            if (++i >= argc) throw std::runtime_error(std::string(name) + ": a value expected");
            return argv[i];
        };
        if (a == "--gguf" || a == "--model" || a == "-m") gguf = val(a.c_str());
        else if (a == "--prompt-ids") ids_file = val("--prompt-ids");
        else if (a == "--prompt") {
            prompt = val("--prompt");
            print_text = true;
        } else if (a == "--tokenize-bin") tok_bin = val("--tokenize-bin");
        else if (a == "--n-predict") n_predict = std::atoi(val("--n-predict").c_str());
        else if (a == "--ctx" || a == "--max-context") opt.ctx = std::atoi(val(a.c_str()).c_str());
        else if (a == "--prefill-chunk") opt.prefill_chunk = std::atoi(val("--prefill-chunk").c_str());
        else if (a == "--prefill-block") opt.prefill_block = std::atoi(val("--prefill-block").c_str());
        else if (a == "--no-ep") opt.ep_prefill = false;
        else if (a == "--ep") opt.ep_prefill = true;
        else if (a == "--expert-vram-gib") opt.expert_vram_gib = std::atof(val("--expert-vram-gib").c_str());
        else if (a == "--pin-ram-gib") opt.pin_ram_gib = std::atof(val("--pin-ram-gib").c_str());
        else if (a == "--gpus" || a == "--device") opt.gpus = parse_ints(val(a.c_str()));
        else if (a == "--layer-split") opt.layer_split = parse_ints(val("--layer-split"));
        else if (a == "--tp") {
            opt.tp = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string v = val("--tp");
                if (v != "auto") opt.tp_heads = parse_ints(v);
            }
        }
        else if (a == "--offload") {
            const std::string m = val("--offload");
            if (m == "auto") opt.offload = ling::OffloadMode::kAuto;
            else if (m == "gpu") opt.offload = ling::OffloadMode::kGpu;
            else if (m == "mix") opt.offload = ling::OffloadMode::kMix;
            else if (m == "cpu") opt.offload = ling::OffloadMode::kCpu;
            else throw std::runtime_error("unknown --offload " + m);
        } else if (a == "--mix-k-gpu") opt.mix_k_gpu = std::atoi(val("--mix-k-gpu").c_str());
        else if (a == "--cpu-threads") opt.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--kv") {
            const std::string m = val("--kv");
            if (m == "fp16" || m == "f16") opt.kv_q8 = false;
            else if (m == "q8" || m == "int8") opt.kv_q8 = true;
            else throw std::runtime_error("unknown --kv " + m);
        } else if (a == "--no-graph") opt.use_graph = false;
        else if (a == "--no-cache-warm") opt.cache_warm = false;
        else if (a == "--mtp") opt.load_mtp = true;
        else if (a == "--mtp-check") {
            opt.load_mtp = true;
            mtp_check = true;
        } else if (a == "--spec-k") {
            const std::string v = val("--spec-k");
            if (v == "auto") {
                spec_k = -1;
                opt.load_mtp = true;
            } else {
                spec_k = std::max(0, std::min(ling::Model::kMaxWin - 1, std::atoi(v.c_str())));
                if (spec_k > 0) opt.load_mtp = true;
            }
        } else if (a == "--draft-floor") {
            draft_floor = (float) std::atof(val("--draft-floor").c_str());
        } else if (a == "--mmproj") {
            opt.mmproj_path = val("--mmproj");
        } else if (a == "--mmi1") {
            mmi1_file = val("--mmi1");
        } else if (a == "--image") {
            image_file = val("--image");
        } else if (a == "--vision-dump-emb") {
            vision_dump_emb = val("--vision-dump-emb");
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--parallel") {
            opt.parallel = std::max(1, std::atoi(val("--parallel").c_str()));
        } else if (a == "--drafting") {
            const ling::drafting::Choice d = ling::drafting::parse(val("--drafting"));
            if (d.known) {
                spec_k = d.spec_k;
                if (d.load_mtp) opt.load_mtp = true;
                draft_measure = d.measure;
            }
        } else if (a == "--vision") {
            const std::string v = val("--vision");
            if (v == "off" || v == "0") opt.mmproj_path.clear();
        } else if (a == "--reserve-gb") opt.reserve_gb = std::atof(val("--reserve-gb").c_str());
        else if (a == "--ram-cap-gib") opt.ram_cap_gib = std::atof(val("--ram-cap-gib").c_str());
        else if (a == "--repeatable") opt.repeatable = true;
        else if (a == "--lane-parity") opt.lane_parity = true;
        else if (a == "--no-promo") opt.no_promo = true;
        else if (a == "--auto-sort-gpus") opt.auto_sort_gpus = true;
        else if (a == "--no-auto-sort-gpus") opt.auto_sort_gpus = false;
        else if (a == "--direct") opt.direct_io = true;
        else if (a == "--no-direct") opt.direct_io = false;
        else if (a == "--recalibrate") opt.recalibrate = true;
        else if (a == "--no-profile") opt.no_profile = true;
        else if (a == "--profile") opt.profile_path = val("--profile");
        else if (a == "--profile-out") opt.profile_out = val("--profile-out");
        else if (a == "--cal-file") opt.cal_file = val("--cal-file");
        else if (a == "--restore-dir") { opt.restore_dir = val("--restore-dir"); restore_dir_named = true; }
        else if (a == "--restore-dir-max-mb") {
            const std::string v = val("--restore-dir-max-mb");
            opt.restore_dir_max_mb = v == "auto" ? -2 : std::max<int64_t>(0, std::atoll(v.c_str()));
        }
        else if (a == "--lookahead") {
            const std::string v = val("--lookahead");
            opt.lookahead = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        } else if (a == "--lookup") {
            const std::string v = val("--lookup");
            lookup_mode = (v == "on" || v == "1") ? 1 : (v == "off" || v == "0" ? 0 : -1);
        } else if (a == "--draft-cum") draft_cum = (float) std::atof(val("--draft-cum").c_str());
        else if (a == "--prefill") (void) val("--prefill");  // accepted for contract compatibility
        else if (a == "--bench-lane") bench_lane = true;
        else if (a == "--dump-decode-logits") dump_decode_logits = val("--dump-decode-logits");
        else if (a == "--temp") temp = (float) std::atof(val("--temp").c_str());
        else if (a == "--top-k") top_k = std::atoi(val("--top-k").c_str());
        else if (a == "--top-p") top_p = (float) std::atof(val("--top-p").c_str());
        else if (a == "--seed") seed = (unsigned) std::strtoul(val("--seed").c_str(), nullptr, 10);
        else if (a == "--print-text") print_text = true;
        else if (a == "--no-stop") no_stop = true;
        else throw std::runtime_error("unknown argument " + a);
    }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "saguaro ling: %s\n", e.what());
        print_usage(stderr);
        return 2;
    }

    // (--parallel is a serve option, as the usage line says: a one-shot run would allocate the extra
    //  conversations' state and KV spans and use conversation 0 only - refuse it instead of paying for that)
    if (!serve_mode && opt.parallel > 1) {
        std::fprintf(stderr, "saguaro ling: --parallel N answers N conversations at once in --serve; "
                             "a one-shot run has one conversation (drop --parallel, or add --serve)\n");
        print_usage(stderr);
        return 2;
    }

    if (bench_lane) {
        const bool ok = ling::par::bench_lane_verify(300);
        return ok ? 0 : 1;
    }
    log_env_settings();
    if (gguf.empty() || (!serve_mode && ids_file.empty() && prompt.empty() && vision_dump_emb.empty())) {
        print_usage(stderr);
        return 1;
    }

    if (const char* sd = std::getenv("LING_SEAM_DIR")) opt.seam_dir = sd;

    // Conversations kept by default: a serve run that named no --restore-dir keeps its .lingrp restore points in the
    // folder beside the model (ling::sys::default_restore_dir) - the same folder the setup writes into the config -
    // so a restart answers on from its restore points instead of re-reading every prompt. --restore-dir still
    // decides (its empty value keeps the points in memory only, the old state); a folder that cannot be written
    // skips its saves with a line in the log, as every disk restore path does.
    if (serve_mode && !restore_dir_named) opt.restore_dir = ling::sys::default_restore_dir(gguf).string();

    try {
        const auto t_load0 = std::chrono::steady_clock::now();
        ling::Model model(gguf, opt);
        const double load_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::fprintf(stderr, "%s\nload: %.2f s\n", model.info().c_str(), load_s);
        print_mem(opt.gpus);
        if (serve_mode)
            return serve_loop(model, spec_k, draft_floor, draft_cum, lookup_mode, opt.recalibrate, draft_measure);

        if (!vision_dump_emb.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--vision-dump-emb requires --mmproj PATH");
            CliPic pic;
            std::string verr;
            if (!mmi1_file.empty()) {
                std::vector<CliPic> vp;
                if (!read_mmi1_file(mmi1_file, vp, verr) || vp.empty()) throw std::runtime_error(verr);
                pic = std::move(vp[0]);
            } else if (!image_file.empty()) {
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
            } else {
                throw std::runtime_error("--vision-dump-emb requires --image or --mmi1");
            }
            std::vector<float> rows;
            const auto tv0 = std::chrono::steady_clock::now();
            if (!model.encode_image(pic.rgb.data(), pic.width, pic.height, rows, verr)) throw std::runtime_error(verr);
            const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
            std::ofstream of(vision_dump_emb, std::ios::binary);
            of.write((const char*) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
            std::fprintf(stderr, "vision: %dx%d -> %zu tokens (%zu floats) in %.1f ms (room=%s)\n",
                         pic.width, pic.height, rows.size() / (size_t) model.cfg().n_embd, rows.size(), vms,
                         model.vision_room());
            return 0;
        }

        std::vector<int> ids = !ids_file.empty() ? read_ids(ids_file) : tokenize(tok_bin, gguf, prompt);

        if (!mmi1_file.empty() || !image_file.empty()) {
            const ling::VisionGeo* vg = model.vision();
            if (!vg) throw std::runtime_error("--image / --mmi1 requires --mmproj PATH");
            std::vector<CliPic> pics;
            std::string verr;
            if (!mmi1_file.empty()) {
                if (!read_mmi1_file(mmi1_file, pics, verr)) throw std::runtime_error(verr);
            } else {
                CliPic pic;
                if (!read_ppm_or_image(image_file, *vg, pic, verr)) throw std::runtime_error(verr);
                // Expand single <|image_pad|> placeholder in ids if present; otherwise insert <|vision_start|>...<|vision_end|> before user text
                const int ntok = vg->tokens(pic.width, pic.height);
                std::vector<int> expanded;
                bool found = false;
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (!found && ids[k] == vg->image_token) {
                        pic.start = (int64_t) expanded.size();
                        for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                        found = true;
                    } else {
                        expanded.push_back(ids[k]);
                    }
                }
                if (!found) {
                    // Wrap with standard Ling chat template if raw prompt was passed
                    expanded.clear();
                    expanded.push_back(vg->image_start);
                    pic.start = (int64_t) expanded.size();
                    for (int j = 0; j < ntok; ++j) expanded.push_back(vg->image_token);
                    expanded.push_back(vg->image_end);
                    expanded.insert(expanded.end(), ids.begin(), ids.end());
                }
                ids = std::move(expanded);
                pics.push_back(std::move(pic));
            }
            std::vector<ling::Model::Image> mimgs;
            for (const auto& q : pics) {
                ling::Model::Image im;
                im.start = q.start;
                im.width = q.width;
                im.height = q.height;
                const auto tv0 = std::chrono::steady_clock::now();
                if (!model.encode_image(q.rgb.data(), q.width, q.height, im.rows, verr)) throw std::runtime_error(verr);
                const double vms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3;
                std::fprintf(stderr, "vision: %dx%d (%zu tok) encoded in %.1f ms (room=%s)\n",
                             q.width, q.height, im.rows.size() / (size_t) model.cfg().n_embd, vms, model.vision_room());
                mimgs.push_back(std::move(im));
            }
            model.set_images(std::move(mimgs));
        }
        if (ids.empty()) throw std::runtime_error("empty prompt");
        if ((int) ids.size() + n_predict > opt.ctx) throw std::runtime_error("sequence does not fit --ctx");

        const ling::Config& c = model.cfg();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= c.vocab) {
                throw std::runtime_error("prompt token id " + std::to_string(ids[i]) + " at index " +
                                         std::to_string(i) + " out of range [0, " + std::to_string(c.vocab) + ")");
            }
        }
        const char* lo = std::getenv("LING_LOGITS_OUT");
        FILE* lf = lo != nullptr ? std::fopen(lo, "wb") : nullptr;
        if (lo != nullptr && lf == nullptr) throw std::runtime_error(std::string("cannot open ") + lo);

        if (mtp_check) {
            const char* mlo = std::getenv("LING_MTP_LOGITS_OUT");
            FILE* mlf = mlo != nullptr ? std::fopen(mlo, "wb") : nullptr;
            std::vector<float> h_log((size_t) c.vocab);
            float* d_hn_copy = nullptr;
            cudaSetDevice(model.output_dev());
            cudaMalloc(&d_hn_copy, (size_t) c.n_embd * 4);
            for (size_t t = 0; t < ids.size(); ++t) {
                const float* lg = model.step(ids[t], (int) t);
                if (lf != nullptr) {
                    cudaMemcpyAsync(h_log.data(), lg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                    model.output_stream());
                    cudaStreamSynchronize(model.output_stream());
                    std::fwrite(h_log.data(), 4, (size_t) c.vocab, lf);
                }
                if (t + 1 < ids.size()) {
                    cudaMemcpyAsync(d_hn_copy, model.last_h_nextn(), (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice,
                                    model.output_stream());
                    const float* mlg = model.mtp_step(d_hn_copy, ids[t + 1], (int) t + 1);
                    if (mlf != nullptr) {
                        cudaMemcpyAsync(h_log.data(), mlg, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_log.data(), 4, (size_t) c.vocab, mlf);
                    }
                }
            }
            cudaFree(d_hn_copy);
            if (mlf != nullptr) std::fclose(mlf);
            if (lf != nullptr) std::fclose(lf);
            std::fprintf(stderr, "mtp-check: completed %zu trunk + %zu MTP positions\n", ids.size(),
                         ids.size() > 0 ? ids.size() - 1 : 0);
            return 0;
        }

        std::vector<float> all_logits;
        const auto t_pf0 = std::chrono::steady_clock::now();
        const float* logits = model.prefill(ids.data(), (int) ids.size(), 0, lf != nullptr ? &all_logits : nullptr);
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        FILE* dlf = !dump_decode_logits.empty() ? std::fopen(dump_decode_logits.c_str(), "wb") : nullptr;
        auto dump_one_logit = [&](const float* dev_lg) {
            if (dlf == nullptr) return;
            std::vector<float> hlg((size_t) c.vocab);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(hlg.data(), dev_lg, (size_t) c.vocab * sizeof(float), cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            std::fwrite(hlg.data(), sizeof(float), (size_t) c.vocab, dlf);
        };
        dump_one_logit(logits);
        const double pf_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        const double warm_s = model.last_warm_s();
        const double pf_compute_s = std::max(1e-6, pf_total_s - warm_s);
        std::fprintf(stderr, "prompt: %zu tokens in %.3f s (%.1f t/s; compute %.3f s = %.1f t/s, cache warm %.3f s)\n",
                     ids.size(), pf_total_s, (double) ids.size() / pf_total_s, pf_compute_s,
                     (double) ids.size() / pf_compute_s, warm_s);
        if (lf != nullptr && !all_logits.empty()) {
            std::fwrite(all_logits.data(), 4, all_logits.size(), lf);
        }

        std::vector<int> out;
        std::vector<float> h_logits;
        if (temp > 0.0f || lf != nullptr) h_logits.resize((size_t) c.vocab);
        std::mt19937 rng(seed);
        int pos = (int) ids.size();
        unsigned long long spec_drafted = 0, spec_accepted = 0, spec_steps = 0;
        const bool use_spec = (spec_k != 0) && model.has_mtp() && lf == nullptr;
        const auto t_dec0 = std::chrono::steady_clock::now();

        auto pick_token = [&](const float* lg_row) -> int {
            if (temp <= 0.0f) return model.argmax_logits(lg_row);
            cudaSetDevice(model.output_dev());
            cudaMemcpyAsync(h_logits.data(), lg_row, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                            model.output_stream());
            cudaStreamSynchronize(model.output_stream());
            return sample_host(h_logits, temp, top_k, top_p, rng);
        };
        auto emit_tok = [&](int tok) -> bool {
            if (!no_stop && c.is_stop_id(tok)) return false;
            out.push_back(tok);
            if (print_text) {
                const std::string piece = model.detokenize_one(tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            return true;
        };

        if (!use_spec) {
            for (int g = 0; g < n_predict; ++g) {
                const int next_id = pick_token(logits);
                if (!emit_tok(next_id)) break;
                if (g + 1 < n_predict || lf != nullptr || dlf != nullptr) {
                    logits = model.step(next_id, pos++);
                    dump_one_logit(logits);
                    if (lf != nullptr) {
                        cudaSetDevice(model.output_dev());
                        cudaMemcpyAsync(h_logits.data(), logits, (size_t) c.vocab * 4, cudaMemcpyDeviceToHost,
                                        model.output_stream());
                        cudaStreamSynchronize(model.output_stream());
                        std::fwrite(h_logits.data(), 4, (size_t) c.vocab, lf);
                    }
                }
            }
        } else {
            // Adaptive speculative window controller (Playbook ch. 08: Extra streak + break-even backoff)
            const bool auto_spec = (spec_k < 0);
            const bool high_vram = model.vram_res_frac() >= 0.65;
            const int base_k = auto_spec ? (high_vram ? 1 : 2) : spec_k;
            const int max_k_lim = auto_spec ? 2 : spec_k;
            const float f0 = auto_spec ? 0.25f : 0.0f;
            int streak = 0, pause = 0, wait_p = 16;
            double acc_ema = 0.65;

            int cur_tok = pick_token(logits);
            bool alive = (n_predict > 0) && emit_tok(cur_tok);
            std::vector<int> drafts;
            std::vector<float> confs;
            while (alive && (int) out.size() < n_predict && pos < opt.ctx - 1) {
                const int rem = std::min(n_predict - (int) out.size(), opt.ctx - 1 - pos);
                int want_k = base_k;
                if (auto_spec) {
                    if (pause > 0) {
                        --pause;
                        want_k = 0;
                    } else {
                        want_k = std::min(max_k_lim, base_k + (streak >= 2 ? 1 : 0));
                    }
                }
                want_k = std::min(want_k, std::min(ling::Model::kMaxWin - 1, rem - 1));
                drafts.clear();
                if (want_k > 0) {
                    model.mtp_draft(cur_tok, pos, want_k, draft_floor, drafts, confs, f0);
                }
                const int K = (int) drafts.size();
                if (K == 0) {
                    logits = model.step(cur_tok, pos++);
                dump_one_logit(logits);
                    cur_tok = pick_token(logits);
                    alive = emit_tok(cur_tok);
                    ++spec_steps;
                    continue;
                }
                int win_toks[ling::Model::kMaxWin];
                win_toks[0] = cur_tok;
                for (int i = 0; i < K; ++i) win_toks[1 + i] = drafts[(size_t) i];
                const int W = 1 + K;
                const float* wlogits = model.step_window(win_toks, W, pos);

                int pred[ling::Model::kMaxWin];
                if (temp <= 0.0f) {
                    model.argmax_rows(wlogits, W, pred);
                } else {
                    for (int t = 0; t < W; ++t) pred[t] = pick_token(wlogits + (size_t) t * c.vocab);
                }

                int kept = 0;
                while (kept < K && pred[kept] == drafts[(size_t) kept]) ++kept;
                const int n_accept = 1 + kept;  // trunk positions [pos .. pos + kept] accepted
                model.commit_window(n_accept, W, pos, win_toks);
                pos += n_accept;

                spec_drafted += (unsigned long long) K;
                spec_accepted += (unsigned long long) kept;
                ++spec_steps;

                if (auto_spec) {
                    streak = (kept == K) ? (streak + 1) : 0;
                    const double step_rate = (double) kept / (double) K;
                    acc_ema = 0.85 * acc_ema + 0.15 * step_rate;
                    const double be = 0.25;
                    if (acc_ema < be) {
                        pause = wait_p;
                        wait_p = std::min(wait_p * 2, 128);
                        acc_ema = 0.55;
                    } else if (kept > 0) {
                        wait_p = 16;
                    }
                }

                // Emit accepted drafts + bonus token pred[kept]
                for (int i = 0; i < kept && (int) out.size() < n_predict; ++i) {
                    alive = emit_tok(drafts[(size_t) i]);
                    if (!alive) break;
                }
                if (!alive || (int) out.size() >= n_predict) break;
                cur_tok = pred[kept];
                alive = emit_tok(cur_tok);
            }
        }
        cudaSetDevice(model.output_dev());
        cudaStreamSynchronize(model.output_stream());
        const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (print_text && !out.empty()) {
            std::printf("\n");
            std::fflush(stdout);
        }

        if (!out.empty()) {
            std::fprintf(stderr, "decode: %zu tokens in %.3f s (%.2f t/s)\n", out.size(), dec_s,
                         dec_s > 0.0 ? (double) out.size() / dec_s : 0.0);
            if (!print_text) {
                std::printf("ids:");
                for (int id : out) std::printf(" %d", id);
                std::printf("\n");
            }
        }

        if (use_spec && spec_steps > 0) {
            std::fprintf(stderr, "speculative (MTP): %llu/%llu drafts accepted (%.1f%%), avg %.2f tok/step (%llu steps)\n",
                         spec_accepted, spec_drafted,
                         spec_drafted > 0 ? 100.0 * (double) spec_accepted / (double) spec_drafted : 0.0,
                         (double) out.size() / (double) spec_steps, spec_steps);
        }
        const ling::TierStats st = model.stats();
        if (st.picks > 0) {
            std::fprintf(stderr,
                         "expert tier (decode): %llu/%llu VRAM hits (%.1f%%), %llu copied, %llu admitted, %llu cpu-lane\n",
                         st.vram_hits, st.picks, 100.0 * (double) st.vram_hits / (double) st.picks, st.copied,
                         st.admitted, st.cpu_lane);
        }
        if (int ke = hy4::k::errors(); ke > 0)
            std::fprintf(stderr, "WARNING: %d kernel launch errors (%s)\n", ke, hy4::k::first_fault().c_str());
        if (lf != nullptr) std::fclose(lf);
        if (dlf != nullptr) std::fclose(dlf);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "saguaro ling: %s\n", e.what());
        return 1;
    }
    return 0;
}
