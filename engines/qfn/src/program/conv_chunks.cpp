// src/program/conv_chunks.cpp - the conversation-owned K/V registry's rule (see conv_chunks.hpp).  Pure
// bookkeeping: the Ledger is header-only and the window is injected, so this translation unit and its test
// run on CPU with no driver and no engine (the vmm_grow_test / ledger_test pattern).
#include "conv_chunks.hpp"

namespace strata::program::conv_chunks {

void ConvChunks::set_slot(int slot, int dev, Window& window) {
    auto it = slot_conv_.find(slot);
    if (it != slot_conv_.end()) unbind_locked(slot);   // a slot replaced while it shows a conversation lets it go
    slots_[slot] = Slot{dev, &window};
}

int ConvChunks::slot_dev(int slot) const {
    auto it = slots_.find(slot);
    return it != slots_.end() ? it->second.dev : -1;
}

bool ConvChunks::own(ConvId conv, int dev, int part, std::vector<VmmChunk> handles,
                     std::vector<VmmChunk>* out_old) {
    if (gran_ == 0 || handles.empty()) return false;
    auto& parts = convs_[conv];
    auto it = parts.find(PartKey{dev, part});
    size_t old_n = 0;
    if (it != parts.end()) {
        // REVIEW N4: a re-own that drops the old handles would lose them silently - the registry cannot free
        // them (it only holds the handles), so a caller that takes no `out` cannot replace them: refuse
        // BEFORE mutating anything, rather than overwrite the handles out of existence.
        if (out_old == nullptr && !it->second.handles.empty()) return false;
        old_n = it->second.handles.size();
    }
    // REVIEW N-R5-1: a slot that shows the conversation lets it go FIRST, the way release() does: its window
    // maps the conversation's chunks on its card, so moving handles under a live binding would leave the
    // window mapped to chunks the conversation no longer holds (and unbind would then unmap by a different
    // count than bind mapped).  The unbind runs before any handle moves, so it unmaps exactly what bind did.
    const int bound = bound_slot(conv);
    if (bound != kNoSlot) unbind_locked(bound);
    if (it != parts.end() && out_old != nullptr) {
        // the conversation grew into this part: give the old handles back and move the charge with them
        *out_old = std::move(it->second.handles);
    }
    uncharge(conv, dev, old_n);
    Part& p = parts[PartKey{dev, part}];
    p.handles = std::move(handles);
    charge(conv, dev, p.handles.size());
    return true;
}

bool ConvChunks::release(ConvId conv, int dev, int part, std::vector<VmmChunk>* out) {
    auto cit = convs_.find(conv);
    if (cit == convs_.end()) return false;
    auto it = cit->second.find(PartKey{dev, part});
    if (it == cit->second.end()) return false;
    // REVIEW N-R3-1: a release whose caller takes no `out` would destroy the handles with the map entry -
    // the registry cannot free them (it only holds the handles), so nobody could ever free them: refuse
    // BEFORE mutating anything, the same refusal own() makes for the same reason (REVIEW N4).
    if (out == nullptr && !it->second.handles.empty()) return false;
    // a slot that shows this conversation lets it go first: its window still maps these chunks
    auto sit = conv_slot_.find(conv);
    if (sit != conv_slot_.end()) unbind_locked(sit->second);
    const size_t n = it->second.handles.size();
    if (out != nullptr) *out = std::move(it->second.handles);
    uncharge(conv, dev, n);
    cit->second.erase(it);
    if (cit->second.empty()) convs_.erase(cit);
    return true;
}

const std::vector<VmmChunk>* ConvChunks::chunks(ConvId conv, int dev, int part) const {
    auto cit = convs_.find(conv);
    if (cit == convs_.end()) return nullptr;
    auto it = cit->second.find(PartKey{dev, part});
    return it != cit->second.end() ? &it->second.handles : nullptr;
}

std::vector<VmmChunk> ConvChunks::chunks_on(ConvId conv, int dev) const {
    std::vector<VmmChunk> all;
    auto cit = convs_.find(conv);
    if (cit == convs_.end()) return all;
    for (const auto& [key, p] : cit->second) {   // PartKey orders by (dev, part): the slot's card's parts, in order
        if (key.dev != dev) continue;
        all.insert(all.end(), p.handles.begin(), p.handles.end());
    }
    return all;
}

bool ConvChunks::bind(int slot, ConvId conv) {
    auto sit = slots_.find(slot);
    if (sit == slots_.end() || sit->second.window == nullptr) return false;
    auto bit = conv_slot_.find(conv);
    if (bit != conv_slot_.end()) {
        // already bound: the same slot is a no-op, another slot is the one-row-at-a-time rule refusing (SCHED-3)
        return bit->second == slot;
    }
    const std::vector<VmmChunk> all = chunks_on(conv, sit->second.dev);
    const int64_t n = (int64_t) all.size();
    if (n == 0 || n > sit->second.window->n_chunks()) return false;
    size_t i = 0;
    const bool ok = sit->second.window->map_range(
        0, n, [&]() -> VmmChunk { return i < all.size() ? all[i++] : (VmmChunk) 0; });
    if (!ok) return false;
    slot_conv_[slot] = conv;
    conv_slot_[conv] = slot;
    return true;
}

void ConvChunks::unbind(int slot) { unbind_locked(slot); }

void ConvChunks::unbind_locked(int slot) {
    auto it = slot_conv_.find(slot);
    if (it == slot_conv_.end()) return;
    const ConvId conv = it->second;
    auto sit = slots_.find(slot);
    if (sit != slots_.end() && sit->second.window != nullptr) {
        // unmap the window's chunks and hand them back - the conversation keeps them (and its bytes); this
        // frees nothing (the handles went back to the conversation's own list at own())
        const std::vector<VmmChunk> all = chunks_on(conv, sit->second.dev);
        const int64_t n = (int64_t) all.size();
        for (int64_t c = 0; c < n; ++c) (void) sit->second.window->unmap(c);
    }
    slot_conv_.erase(it);
    conv_slot_.erase(conv);
}

ConvId ConvChunks::bound_conv(int slot) const {
    auto it = slot_conv_.find(slot);
    return it != slot_conv_.end() ? it->second : kNoConv;
}

int ConvChunks::bound_slot(ConvId conv) const {
    auto it = conv_slot_.find(conv);
    return it != conv_slot_.end() ? it->second : kNoSlot;
}

void ConvChunks::charge(ConvId conv, int dev, size_t chunks) {
    if (chunks == 0 || gran_ == 0) return;
    ledger_.note_alloc(Where::device, dev, kNoNode, chunks * gran_, tag_for(conv, dev));
}

void ConvChunks::uncharge(ConvId conv, int dev, size_t chunks) {
    if (chunks == 0 || gran_ == 0) return;
    ledger_.note_free(Where::device, dev, kNoNode, chunks * gran_, tag_for(conv, dev));
}

}  // namespace strata::program::conv_chunks
