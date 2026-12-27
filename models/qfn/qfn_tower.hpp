// models/qfn/qfn_tower.hpp - QFN's pictures on the model host: the external reader vision-qfn (engines/qfn/tools/vision,
// llama.cpp's mtmd) behind the vision::Tower seat, as Glimmer's tower drives vision-glimmer.  The reader takes one image
// file a call (serve/qfn_engine.py's Vision), so a request's IMG1 blob goes to it picture by picture, each a BMP with
// the server's pixels, and its SVE1 records are joined in prompt order.
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <chrono>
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
        uint64_t loan = 0;                // its VRAM while it runs ("elastic_mib")
        double idle_s = 30;               // it leaves the card this long after its last picture ("elastic_idle_s")
    };

    explicit QfnTower(const Config& cfg);   // throws std::runtime_error: a file is missing
    ~QfnTower() override;
    QfnTower(const QfnTower&) = delete;
    QfnTower& operator=(const QfnTower&) = delete;

    /// The loan on top of the room a card keeps for the graphs and work space of steps that go on (VLEND: the floor with
    /// the encoder's share).
    uint64_t peak_bytes() const override { return cfg_.gpu ? cfg_.loan + kCardFloor : 0; }
    int tokens_per_picture() const override { return cfg_.max_tokens; }
    /// On the card, else - it did not start there, or ran out of memory - on the CPU, this request only.
    bool encode(const std::string& blob, const std::string& out, std::string& err, const std::atomic<bool>* abandon) override;
    static constexpr uint64_t kCardFloor = 256ull << 20;
    bool on_gpu() const override { return on_gpu_; }
    vision::PlacePlan place(const vision::PlaceFacts& f) const override;
    void set_gpu(bool gpu) override {   // (the loop's thread: no lock)
        want_gpu_.store(gpu && cfg_.gpu);
        used_.store(now());
    }
    int device() const override { return dev_.load(); }
    void set_device(int dev) override { dev_.store(dev); }   // (before the first encode)
    void release() override;
    bool resident() const override { return on_card_.load(); }
    bool release_idle() override;

private:
    bool encode_once(const std::string& blob, const std::string& out, bool gpu, std::string& err, const std::atomic<bool>* abandon);
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    bool ensure_running(bool gpu, std::string& err);
    bool start(const std::string& exe, bool gpu, std::string& err);
    void stop_locked();

    Config cfg_;
    std::mutex mu_;
    std::unique_ptr<glimmer::vision::VisionProc> proc_;
    bool started_ = false, running_gpu_ = false;
    std::atomic<bool> on_gpu_{false}, want_gpu_{false}, on_card_{false};
    std::atomic<double> used_{0};
    std::atomic<int> dev_{0};
};

}  // namespace saguaro::model::qfn
