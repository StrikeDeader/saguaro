// runtime/sample/src/device_picker.cpp - picker.hpp on a card. One source for CUDA and HIP (hip_compat).
#include "saguaro/mem/gpu_queues.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sample/picker.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace saguaro::sample {
namespace {

class DevicePicker final : public WindowPicker {
public:
    DevicePicker(mem::PartMemory& memory, int dev, const Sampler::Backend& backend) : mem_(memory), dev_(dev), be_(backend) {}
    ~DevicePicker() override {
        release();
        if (stream_ && mine_ && cudaSetDevice(dev_) == cudaSuccess) cudaStreamDestroy(stream_);
    }

    void reserve(const float* window, int rows, int width, int vocab) override {
        room((size_t) rows * (size_t) width * (1 + 256));   // the drafts or tokens, and a penalty window
        // one sampled pick: the kernels' own scratch is had now, not when the card is full
        PickRow r;
        std::vector<int32_t> out((size_t) width), drafts((size_t) width, 0);
        r.logits = window;
        r.n = width;
        r.drafts = drafts.data();
        r.out = out.data();
        pick({&r, 1}, vocab);
    }

    bool pick(std::span<PickRow> rows, int vocab) override {
        // staged in one copy: [the tokens' slots] then each row's drafts and history
        size_t outs = 0, in = 0;
        for (const PickRow& r : rows)
            if (r.card_can()) {
                outs += (size_t) r.n;
                in += (size_t) (r.n - 1) + (r.hist ? (size_t) r.n * (size_t) r.hist_len : 0);
            }
        if (outs == 0) return true;
        if (cudaSetDevice(dev_) != cudaSuccess || !room(outs + in)) return false;
        size_t at = outs;
        for (const PickRow& r : rows) {
            if (!r.card_can()) continue;
            at = put(at, r.drafts, (size_t) (r.n - 1));
            if (r.hist) at = put(at, r.hist, (size_t) r.n * (size_t) r.hist_len);
        }
        if (in && cudaMemcpyAsync(card_ + outs, host_ + outs, in * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        size_t o = 0;
        at = outs;
        launched_.assign(rows.size(), 0);
        for (size_t i = 0; i < rows.size(); ++i) {
            const PickRow& r = rows[i];
            if (!r.card_can()) continue;
            const int32_t* drafts = card_ + at;
            at += (size_t) (r.n - 1);
            const int32_t* hist = r.hist ? card_ + at : nullptr;
            if (r.hist) at += (size_t) r.n * (size_t) r.hist_len;
            const int h = r.hist ? r.hist_len : 0;
            // accept.hpp's methods: a greedy request by exact match, a sampled one by rejection (no q list: point masses)
            if (greedy_request(r.p)) {
                be_.sample_tokens(r.logits, r.n, vocab, hist, h, r.p, card_ + o, stream_);
                launched_[i] = 1;
            } else {
                launched_[i] = be_.sample_tokens_spec(r.logits, r.n, vocab, hist, h, r.p, drafts, nullptr, 0, card_ + o, stream_);
            }
            o += (size_t) r.n;
        }
        if (cudaMemcpyAsync(host_, card_, outs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return false;
        o = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (!rows[i].card_can()) continue;
            if (launched_[i]) std::memcpy(rows[i].out, host_ + o, (size_t) rows[i].n * sizeof(int32_t)), rows[i].done = true;
            o += (size_t) rows[i].n;
        }
        return true;
    }

private:
    size_t put(size_t at, const int32_t* v, size_t n) {
        if (n) std::memcpy(host_ + at, v, n * sizeof(int32_t));
        return at + n;
    }
    // both sides of the staging; the stream is idle here (every pick ends in a wait)
    bool room(size_t n) {
        if (!stream_ && (cudaSetDevice(dev_) != cudaSuccess || (stream_ = mem::host_wait_stream(dev_, mine_)) == nullptr)) return false;
        if (n <= room_) return true;
        n = std::max(n, 2 * room_);
        release();
        card_ = static_cast<int32_t*>(mem_.alloc(dev_, n * sizeof(int32_t)));
        host_ = static_cast<int32_t*>(mem_.alloc_pinned(n * sizeof(int32_t)));
        if (!card_ || !host_) {
            release();
            return false;
        }
        room_ = n;
        return true;
    }
    void release() {
        if (card_) mem_.release(card_, dev_);
        if (host_) mem_.release_pinned(host_);
        card_ = host_ = nullptr;
        room_ = 0;
    }

    mem::PartMemory& mem_;
    int dev_;
    Sampler::Backend be_;
    cudaStream_t stream_ = nullptr;
    bool mine_ = true;
    int32_t *card_ = nullptr, *host_ = nullptr;
    size_t room_ = 0;
    std::vector<char> launched_;
};

}  // namespace

std::unique_ptr<WindowPicker> make_device_picker(mem::PartMemory& memory, int dev, const Sampler::Backend& backend) {
    return std::make_unique<DevicePicker>(memory, dev, backend);
}

}  // namespace saguaro::sample
