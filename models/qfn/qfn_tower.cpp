// models/qfn/qfn_tower.cpp - see qfn_tower.hpp.
#include "qfn_tower.hpp"

#include "glimmer/vision/glm_proc.hpp"
#include "saguaro/sched/img1.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace saguaro::model::qfn {

// The engine loads its own kernels at once (qfn_engine.cpp sets it after this): the reader's would take its start's time
// and its room on the card.  A value from outside stays.
static const bool kLazyModules = std::getenv("CUDA_MODULE_LOADING") == nullptr;

namespace fs = std::filesystem;

namespace {

struct File {
    std::FILE* f = nullptr;
    ~File() { close(); }
    bool close() {
        const bool ok = f == nullptr || std::fclose(f) == 0;
        f = nullptr;
        return ok;
    }
};

// 24-bit BMP, bottom row first: every image reader takes it and the pixels stay what they are.
bool write_bmp(const std::string& path, const std::vector<uint8_t>& rgb, int32_t w, int32_t h) {
    const size_t line = ((size_t) w * 3 + 3) / 4 * 4;
    std::vector<uint8_t> b(54 + line * (size_t) h, 0);
    auto u32 = [&](size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); };
    b[0] = 'B', b[1] = 'M';
    u32(2, (uint32_t) b.size());
    u32(10, 54);
    u32(14, 40);
    u32(18, (uint32_t) w);
    u32(22, (uint32_t) h);
    b[26] = 1, b[28] = 24;
    u32(34, (uint32_t) (line * (size_t) h));
    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* s = rgb.data() + (size_t) (h - 1 - y) * (size_t) w * 3;
        uint8_t* d = b.data() + 54 + (size_t) y * line;
        for (int32_t x = 0; x < w; ++x) d[x * 3] = s[x * 3 + 2], d[x * 3 + 1] = s[x * 3 + 1], d[x * 3 + 2] = s[x * 3];
    }
    File f{std::fopen(path.c_str(), "wb")};
    return f.f != nullptr && std::fwrite(b.data(), 1, b.size(), f.f) == b.size() && f.close();
}

bool append(const std::string& path, std::FILE* to) {
    File f{std::fopen(path.c_str(), "rb")};
    if (f.f == nullptr) return false;
    std::vector<char> b(1 << 20);
    size_t n = 0;
    while ((n = std::fread(b.data(), 1, b.size(), f.f)) > 0)
        if (std::fwrite(b.data(), 1, n, to) != n) return false;
    return std::ferror(f.f) == 0;
}

}  // namespace

QfnTower::QfnTower(const Config& cfg) : cfg_(cfg), proc_(std::make_unique<glimmer::vision::VisionProc>()) {
    std::error_code ec;
    if (cfg_.exe.empty() || !fs::is_regular_file(cfg_.exe, ec))
        throw std::runtime_error("the picture reader " + (cfg_.exe.empty() ? std::string("is not named (--vision-exe)") : cfg_.exe + " is not a file"));
    if (!fs::is_regular_file(cfg_.mmproj, ec)) throw std::runtime_error("the picture reader's mmproj " + cfg_.mmproj + " is not a file");
}

QfnTower::~QfnTower() {
    std::lock_guard lk(mu_);
    stop_locked();
}

void QfnTower::stop_locked() {
    proc_->stop();
    started_ = false;
    on_card_ = false;
}

void QfnTower::release() {
    std::lock_guard lk(mu_);
    if (started_ && running_gpu_) stop_locked();
}

bool QfnTower::release_idle() {
    if (now() - used_.load() < cfg_.idle_s) return false;
    std::unique_lock lk(mu_, std::try_to_lock);
    if (!lk.owns_lock()) return false;   // (an encode runs)
    if (started_ && running_gpu_) stop_locked();
    return true;
}

vision::PlacePlan QfnTower::place(const vision::PlaceFacts& f) const {   // (GlimmerTower::place)
    vision::PlacePlan plan;
    if (!cfg_.gpu) return plan;
    if (f.free_vram >= f.loan) {
        plan.gpu = true;
        return plan;
    }
    const uint64_t need = f.loan - f.free_vram;
    if (f.parkable >= need && f.host_ram >= need) {
        plan.gpu = true;
        plan.park_bytes = need;
    }
    return plan;
}

bool QfnTower::start(const std::string& exe, bool gpu, std::string& err) {
    std::vector<std::string> args = {exe, "--mmproj", cfg_.mmproj, "--model", cfg_.model};
    if (gpu) {
        args.push_back("--gpu");
        args.push_back("--warmup-lazy");
    }
    auto num = [&](const char* k, int v) {
        if (v > 0) args.push_back(k), args.push_back(std::to_string(v));
    };
    num("--threads", cfg_.threads);
    num("--max-tokens", cfg_.max_tokens);
    num("--min-tokens", cfg_.min_tokens);
    if (cfg_.no_pad) args.push_back("--no-pad-resize");
    if (!proc_->start(args, err, gpu ? glimmer::vision::one_card_env(dev_) : glimmer::vision::ProcEnv{},
                      kLazyModules ? "CUDA_MODULE_LOADING" : "")) {
        err = "the picture reader could not start: " + err;
        return false;
    }
    std::string line;
    auto answer = [&] { return line.rfind("READY ", 0) == 0 || line.rfind("ERR ", 0) == 0; };
    while (proc_->readline(line, err) && !answer()) {}   // (a reader that dies may print a debugger's lines first)
    if (line.rfind("READY ", 0) != 0) {
        err = "the picture reader did not start" + (answer() ? ": " + line.substr(4) : std::string(" (its own message is in the log above)"));
        proc_->stop();
        return false;
    }
    if (const int64_t n = std::atoll(line.c_str() + 6); cfg_.n_embd > 0 && n != cfg_.n_embd) {
        err = "the picture reader's rows are " + std::to_string(n) + " wide, the model's " + std::to_string(cfg_.n_embd);
        proc_->stop();
        return false;
    }
    started_ = true;
    running_gpu_ = gpu;
    on_gpu_ = gpu;
    on_card_ = gpu;
    return true;
}

bool QfnTower::ensure_running(bool gpu, std::string& err) {
    if (started_ && proc_->alive() && running_gpu_ == gpu) return true;
    if (started_) stop_locked();
    // AMD: vision-qfn-hip needs the card; the same program without a GPU runtime stands beside it
    const fs::path exe(cfg_.exe);
    std::string stem = exe.stem().string(), cpu;
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, "-hip") == 0)
        cpu = (exe.parent_path() / (stem.substr(0, stem.size() - 4) + exe.extension().string())).string();
    std::error_code ec;
    const bool other = !cpu.empty() && fs::is_regular_file(cpu, ec);
    if (!gpu) return start(other ? cpu : cfg_.exe, false, err);
    if (start(cfg_.exe, true, err)) return true;
    if (!other) return false;
    std::fprintf(stderr, "[host] %s; the CPU reader takes this picture\n", err.c_str());
    return start(cpu, false, err);
}

bool QfnTower::encode(const std::string& blob, const std::string& out, std::string& err, const std::atomic<bool>* abandon) {
    std::lock_guard lk(mu_);
    const bool gpu = want_gpu_;
    if (encode_once(blob, out, gpu, err, abandon)) return true;
    if (!gpu || (abandon != nullptr && abandon->load())) return false;
    std::fprintf(stderr, "[host] the pictures could not be read on the card (%s); this request's are read on the CPU\n", err.c_str());
    stop_locked();
    err.clear();
    return encode_once(blob, out, false, err, abandon);
}

bool QfnTower::encode_once(const std::string& blob, const std::string& out, bool gpu, std::string& err, const std::atomic<bool>* abandon) {
    std::vector<sched::Img1Header> heads;
    if (!sched::img1_headers(blob, heads, err)) return false;
    File in{std::fopen(blob.c_str(), "rb")};
    if (in.f == nullptr || std::fseek(in.f, 8, SEEK_SET) != 0) return err = "the picture file cannot be read: " + blob, false;
    if (!ensure_running(gpu, err)) return false;
    File to{std::fopen(out.c_str(), "wb")};
    if (to.f == nullptr) return err = "cannot write " + out, false;
    const std::string pic = out + ".bmp", rows = out + ".one";
    struct Gone {
        const std::string &a, &b;
        ~Gone() {
            std::error_code e;
            fs::remove(a, e);
            fs::remove(b, e);
        }
    } gone{pic, rows};
    std::vector<uint8_t> rgb;
    for (const sched::Img1Header& h : heads) {
        if (abandon != nullptr && abandon->load()) return err = "the encode was abandoned", false;
        rgb.resize((size_t) h.width * (size_t) h.height * 3);
        if (std::fseek(in.f, 16, SEEK_CUR) != 0 || std::fread(rgb.data(), 1, rgb.size(), in.f) != rgb.size())
            return err = "not an IMG1 picture file (pixels)", false;
        if (!write_bmp(pic, rgb, h.width, h.height)) return err = "cannot write " + pic, false;
        std::string line;
        auto answer = [&] { return line.rfind("OK ", 0) == 0 || line.rfind("ERR ", 0) == 0; };
        bool said = proc_->writeline("ENC " + pic + " " + rows, err);
        while (said && (said = proc_->readline(line, err)) && !answer()) {}   // (a debugger's lines, as above)
        if (!said) {
            err = "the picture reader ended: " + err;
            stop_locked();
            return false;
        }
        if (line.rfind("OK ", 0) != 0) {
            err = line.substr(4);
            return false;
        }
        if (!append(rows, to.f)) return err = "the picture reader's rows could not be read", false;
    }
    used_.store(now());
    return to.close() || (err = "cannot write " + out, false);
}

}  // namespace saguaro::model::qfn
