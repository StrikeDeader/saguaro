// models/qfn/qfn_tower.hpp - QFN's pictures on the model host: the external reader vision-qfn (engines/qfn/tools/vision,
// llama.cpp's mtmd) behind the vision::Tower seat, as Glimmer's tower drives vision-glimmer.  The reader takes one image
// file a call (serve/qfn_engine.py's Vision), so a request's IMG1 blob goes to it picture by picture, each a BMP with
// the server's pixels, and its SVE1 records are joined in prompt order.
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

namespace glimmer::vision {
class VisionProc;
}

namespace saguaro::model::qfn {

class QfnTower final : public vision::Tower {
public:
    struct Config {
        std::string exe, mmproj, model;   // the reader, its mmproj, the text model's GGUF (it reads the metadata)
        int64_t n_embd = 0;
        // the config's "vision" entry
        bool gpu = true;
        int max_tokens = 1024, min_tokens = 0, threads = 0;
        bool no_pad = true;               // Qwen4: pictures stretched to the resized sides, not padded
        uint64_t loan = 0;                // its VRAM while it encodes ("elastic_mib")
    };

    explicit QfnTower(const Config& cfg);   // throws std::runtime_error: a file is missing
    ~QfnTower() override;
    QfnTower(const QfnTower&) = delete;
    QfnTower& operator=(const QfnTower&) = delete;

    uint64_t peak_bytes() const override { return cfg_.gpu ? cfg_.loan : 0; }
    int tokens_per_picture() const override { return cfg_.max_tokens; }
    bool encode(const std::string& blob, const std::string& out, std::string& err, const std::atomic<bool>* abandon) override;
    bool on_gpu() const override { return on_gpu_; }
    vision::PlacePlan place(const vision::PlaceFacts& f) const override;
    void set_gpu(bool gpu) override { want_gpu_.store(gpu && cfg_.gpu); }   // (the loop's thread: no lock)

private:
    bool ensure_running(std::string& err);
    bool start(const std::string& exe, bool gpu, std::string& err);
    void stop_locked();

    Config cfg_;
    std::mutex mu_;
    std::unique_ptr<glimmer::vision::VisionProc> proc_;
    bool started_ = false, running_gpu_ = false;
    std::atomic<bool> on_gpu_{false}, want_gpu_{false};
};

}  // namespace saguaro::model::qfn
