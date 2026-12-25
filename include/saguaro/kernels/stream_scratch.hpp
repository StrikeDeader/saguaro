#pragma once
// A kernel's device scratch, one buffer a card and launch stream: what one stream holds is in order, so a buffer is
// idle by its next use there, while several streams of a card run at once (decode stages, reads, the drafter).
#include <cuda_runtime.h>

#include <cstddef>
#include <mutex>
#include <vector>

namespace maya::kernels {

class StreamScratch {
  public:
    /// At least `bytes` on the current card for launches on `stream`; nullptr when there is no room.  A buffer that is
    /// outgrown stays: a captured graph may hold its address.
    void* get(std::size_t bytes, void* stream) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
        const std::lock_guard<std::mutex> hold(mu_);
        Slot* s = nullptr;
        for (Slot& have : slots_)
            if (have.dev == dev && have.stream == stream) s = &have;
        if (s != nullptr && s->bytes >= bytes) return s->p;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (s != nullptr) s->p = p, s->bytes = bytes;
        else slots_.push_back({dev, stream, p, bytes});
        return p;
    }

  private:
    struct Slot {
        int dev;
        void* stream;
        void* p;
        std::size_t bytes;
    };
    std::mutex mu_;
    std::vector<Slot> slots_;
};

}  // namespace maya::kernels
