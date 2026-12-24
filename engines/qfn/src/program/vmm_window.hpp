// src/program/vmm_window.hpp - the thin adapter conv_chunks.hpp names: a row's fixed VA window IS a
// VmmRange (include/saguaro_qfn/core/vmm.hpp), and the conversation-owned registry binds a conversation's chunks
// into it through this.  PLAN-p3-conv-owned-kv items 1-2; ref/ARCH-saguaro.md 5.5 (a row owns a fixed VA
// window per state part because captured graphs keep their pointers - batch_graph_layouts).
//
// The adapter forwards and nothing else: map_range to the range's map_range (whose take() the VmmRange falls
// back to a NEW chunk when it returns 0 - bind() never lets that happen, it hands the conversation's own
// handles, so no chunk is ever made behind the registry's back), unmap to the range's unmap (the handle comes
// back to the caller; unbind() keeps it - the conversation owns it), n_chunks to the range's chunks().  The
// range must outlive the adapter (a slot's window is set up with the slot and released with it).
//
// A template over the range type so the forwarding itself is unit-tested on CPU (the slot_binding_test's fake
// range records what arrived); the engine instantiates it with strata::core::VmmRange, whose methods live in
// the engine's vmm.cpp - the card run checks the driver, this header only ever forwards.
#pragma once

#include "conv_chunks.hpp"

#include "saguaro_qfn/core/vmm.hpp"   // VmmChunk (the handle type) and the range's declarations

#include <cstdint>
#include <functional>

namespace strata::program {

template <class Range>
class VmmWindow : public conv_chunks::Window {
public:
    explicit VmmWindow(Range& range) : range_(&range) {}

    bool map_range(int64_t lo, int64_t hi, const std::function<strata::core::VmmChunk()>& take) override {
        return range_->map_range(lo, hi, take);
    }
    strata::core::VmmChunk unmap(int64_t i) override { return range_->unmap(i); }
    int64_t n_chunks() const override { return range_->chunks(); }

private:
    Range* range_;
};

}  // namespace strata::program
