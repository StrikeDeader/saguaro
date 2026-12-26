// models/glimmer/vision/glm_tower.cpp - Glimmer's seat adapter over the external vision program
// (gl-pictures-141 steps 1 and 5).  See glm_tower.hpp for the shape and the decisions it records.
#include "glimmer/vision/glm_tower.hpp"

#include "glimmer/vision/glm_proc.hpp"

#include "glimmer/glm_place.hpp"   // kVisionLoanEstimate: the loan the planner counts (one place)

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace glimmer::vision {

namespace fs = std::filesystem;

GlimmerTower::GlimmerTower(const Config& cfg) : cfg_(cfg) {
    std::error_code ec;
    if (cfg_.exe.empty())
        throw std::runtime_error("glimmer: the vision program is not configured (the host's --vision-exe)");
    if (!fs::is_regular_file(cfg_.exe, ec))
        throw std::runtime_error("glimmer: the vision program " + cfg_.exe + " is not a file");
    if (cfg_.mmproj.empty())
        throw std::runtime_error("glimmer: the vision tower's mmproj is not configured");
    if (!fs::is_regular_file(cfg_.mmproj, ec))
        throw std::runtime_error("glimmer: the mmproj " + cfg_.mmproj + " is not a file");
    weights_ = fs::file_size(cfg_.mmproj, ec);
    if (ec) weights_ = 0;
    proc_ = std::make_unique<VisionProc>();
}

GlimmerTower::~GlimmerTower() {
    std::lock_guard lk(mu_);
    stop_locked();
}

void GlimmerTower::release() {
    std::lock_guard lk(mu_);
    stop_locked();
}

uint64_t GlimmerTower::peak_bytes() const {
    return saguaro::model::glimmer::kVisionLoanEstimate;
}

void GlimmerTower::stop_locked(bool now) {
    if (proc_) proc_->stop(now);
    started_ = false;
    running_gpu_ = false;   // (step 5) a stopped program has no backend; the next encode starts one
}

saguaro::model::vision::PlacePlan GlimmerTower::place(const saguaro::model::vision::PlaceFacts& f) const {
    // R1's order - choose_place's own (glm_vision.cpp), on the seat's loan: free VRAM now; else the K/V
    // park then the encode (the loop parks park_bytes on its own thread before the encode starts); else
    // the CPU (the CPU program, nothing parked).
    saguaro::model::vision::PlacePlan plan;
    const uint64_t all = running_gpu_ ? 0 : f.loan + weights_;
    if (f.free_vram >= all) {
        plan.gpu = true;
        return plan;
    }
    const uint64_t need = all - f.free_vram;
    if (f.parkable >= need && f.host_ram >= need) {
        plan.gpu = true;
        plan.park_bytes = need;
    }
    return plan;
}

void GlimmerTower::set_gpu(bool gpu) {
    // Only recorded here - and lock-free (the review's F1): pic_place calls this on the loop thread at
    // every picture admission, while the encoder thread's encode holds mu_ across its readline; a lock
    // here would freeze the whole host - every conversation's reads, decodes and cancels - for the rest
    // of an in-flight encode (15-20 s on the CPU per R1's own estimate).  The per-encode semantics hold:
    // encode N read the flag at its start (ensure_running, under mu_), and encode N+1 reads what this
    // encode's place set when it starts.  The restart stays the encoder thread's, so the loop never
    // blocks on a program start either.
    want_gpu_.store(gpu);
}

bool GlimmerTower::on_gpu() const {
    return on_gpu_;
}

bool GlimmerTower::ensure_running(std::string& err, const std::atomic<bool>* abandon) {
    if (started_ && proc_ && proc_->alive() && running_gpu_ == want_gpu_) return true;
    // a program that died, or running at the other backend: a fresh one for this encode (QFN's restart;
    // Q9's place is per encode - a backend switch is a restart, never a reconfiguration)
    if (started_) stop_locked();
    std::vector<std::string> args = {cfg_.exe, "--mmproj", cfg_.mmproj,
                                     "--max-tokens", std::to_string(Limits::tokens_per_picture)};
    if (want_gpu_) args.push_back("--gpu");
    if (cfg_.threads > 0) {
        args.push_back("--threads");
        args.push_back(std::to_string(cfg_.threads));
    }
    if (!proc_->start(args, err, want_gpu_ ? one_card_env(dev_) : ProcEnv{})) {
        err = "glimmer: the vision program could not start: " + err;
        started_ = false;
        return false;
    }
    // the READY handshake (strata_vision.cpp's READY line): the program says its width, or its refusal
    std::string line;
    if (!proc_->readline(line, err, abandon)) {
        if (err.empty()) err = "the vision program ended before READY";
        err = "glimmer: " + err;
        stop_locked(abandon && abandon->load());
        return false;
    }
    if (line.rfind("READY ", 0) != 0) {
        err = "glimmer: the vision program refused: " + (line.rfind("ERR ", 0) == 0 ? line.substr(4) : line);
        stop_locked();
        return false;
    }
    // the width check: the rows the program writes must be the model's embedding width (the mmproj's
    // projection_dim - NcTower's n_out != geo.E refusal's shape, nc_model.cpp:322)
    const int n_embd = std::atoi(line.c_str() + 6);
    if (cfg_.n_embd > 0 && n_embd != (int) cfg_.n_embd) {
        err = "glimmer: the vision program's width (" + std::to_string(n_embd) +
              ") is not the model's embedding width (" + std::to_string(cfg_.n_embd) + ")";
        stop_locked();
        return false;
    }
    started_ = true;
    running_gpu_ = want_gpu_.load();   // (step 5) the program now runs at the backend the place told
    on_gpu_ = want_gpu_;
    return true;
}

bool GlimmerTower::encode(const std::string& blob, const std::string& out, std::string& err,
                          const std::atomic<bool>* abandon) {
    std::lock_guard lk(mu_);
    if (abandon && abandon->load()) { err = "glimmer: the encode was abandoned"; return false; }
    if (!ensure_running(err, abandon)) return false;
    // the quoted paths (the program's rule; a space in a path broke QFN's reader once - #480, and the blob's
    // path is the server's, which the tower cannot bound)
    const std::string cmd = "ENC \"" + blob + "\" \"" + out + "\"";
    if (!proc_->writeline(cmd, err)) {
        err = "glimmer: the vision program ended: " + err;
        stop_locked();
        return false;
    }
    std::string line;
    if (!proc_->readline(line, err, abandon)) {   // (abandoned: the program ends with it, the next picture's starts anew)
        err = "glimmer: the vision program ended mid-encode: " + err;
        stop_locked(abandon && abandon->load());
        return false;
    }
    if (abandon && abandon->load()) { err = "glimmer: the encode was abandoned"; return false; }
    if (line.rfind("OK ", 0) != 0) {
        // the program's words (strata_vision.cpp's ERR line); the program lives - the next encode tries again
        err = line.rfind("ERR ", 0) == 0 ? line.substr(4) : line;
        if (err.empty()) err = "the vision program's answer is not an OK line";
        return false;
    }
    return true;
}

}  // namespace glimmer::vision