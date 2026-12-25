// saguaro/sample/picker.hpp - a decode step's picks where the logits are: one PickRow a chat, only tokens leave the card.
//
// The kernels are the engine's (Sampler::Backend: QFN's sampler.cu); the reference is Sampler::verify on the host.
// A row the card path cannot do stays `done == false` and the caller picks that row alone on the host:
//   - a logit bias (Params::logit_bias is the host's array) and a mask hook (grammar, JSON schema: mask.hpp);
//   - logprobs, which need the row's logits;
//   - a sampled row the split kernels refuse (more than 262,144 ids, no scratch).
//
// The card and the host give the same token except at the last bit of a float: the penalised logit (the card may
// fuse count * frequency + presence), log(min_p) and exp() can differ by one unit there, so two candidates that
// close can swap, or one on a cut's edge can fall on its other side.  Equal logits are no such case: the lower id wins on both.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "saguaro/sample/sampler.hpp"

namespace saguaro::mem {
class PartMemory;
}

namespace saguaro::sample {

struct PickRow {
    const float* logits = nullptr;   // n x vocab, contiguous, in the window
    int n = 0;                       // the cells: n - 1 drafts and the bonus token
    const int32_t* drafts = nullptr; // host: the n - 1 drafts
    const int32_t* hist = nullptr;   // host: n x hist_len (penalty_rows), null without penalties
    int hist_len = 0;
    Params p;                        // p.counter: the reply's position of cell 0
    const MaskHook* mask = nullptr;
    bool logprobs = false;
    int32_t* out = nullptr;          // host: n tokens
    bool done = false;

    bool card_can() const { return p.logit_bias == nullptr && mask == nullptr && !logprobs; }
};

/// The drafts a row's picks keep: the leading cells whose token is the draft they judged.
inline int accepted_prefix(const PickRow& r) {
    int a = 0;
    while (a < r.n - 1 && r.out[a] == r.drafts[a]) ++a;
    return a;
}

class WindowPicker {
public:
    virtual ~WindowPicker() = default;
    /// At load, over the step's window: the buffers for its largest step.
    virtual void reserve(const float* window, int rows, int width, int vocab) = 0;
    /// Picks the rows it can (done = true).  False: the device failed and no row is done.
    virtual bool pick(std::span<PickRow> rows, int vocab) = 0;
};

/// The picker over `backend`'s kernels on card `dev` (device_picker.cpp, GPU builds).
std::unique_ptr<WindowPicker> make_device_picker(mem::PartMemory& memory, int dev, const Sampler::Backend& backend);

}  // namespace saguaro::sample
