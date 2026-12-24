// metal/src/engine/model_file.hpp - the engine's model-file container (PLAN-p8 item 5).
//
// Before P8 item 5 this was gguf_lite.h's gguf::File - the Metal tree's own GGUF parser. The parser is gone:
// the file is read by the shared artifact reader (saguaro::artifact::GgufSource - the strata GGUF reader the
// engine's CPU path already uses, wrapped behind artifact::Source), and what remains here is the engine's OWN
// container: the same fields the kernel layer consumes, populated from the reader at open(). It is the
// engine's and not artifact::TensorRef because the window needs a MUTABLE working set - add_merged_views
// adds split views, ExpertStream::load_dense rebases offsets onto the streamed buffer - and because the
// window wraps ONE whole-file MTLBuffer and addresses every tensor at a FILE-RELATIVE offset inside it.
//
// Field-for-field the old parser's view is preserved, and tests/metal_gguf_lite_parity_test.cpp pins it
// against the frozen gguf_lite on a fixture: same tensor names/shapes/types/byte counts, same file-relative
// offsets, same meta_str / meta_num, same page-rounded map_bytes. A single-shard model (what the engine
// loads - init's `shard1`) is byte-identical to the old view; a path belonging to a split model keeps the
// old single-shard view too (the opened shard's mapping, that shard's tensors), which is all the one-buffer
// wrap can address. Disclosed deltas (REPORT): a split model's LATER shard handed to open() now sees shard
// 0's metadata (the reader's model-level metadata() is shard 0's; the engine passes the first shard), and a
// tensor of an unknown block geometry lists with bytes = 0 instead of ref::block_bytes exiting the process.
#pragma once

#include "saguaro/artifact/gguf_source.hpp"

#include <unistd.h>   // getpagesize: the page-rounded map_bytes, as gguf_lite's mapping had

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::metal_engine {

struct ModelTensor {
    std::string name;
    std::vector<uint64_t> shape;   // ggml order: shape[0] is the contiguous (row) dimension
    int type = -1;
    uint64_t offset = 0;           // from the start of the FILE (data start + tensor offset)
    uint64_t bytes = 0;
};

struct ModelFile {
    std::string path;
    void* map = nullptr;           // the opened shard's read-only mapping (the reader's; lives as long as this)
    size_t map_bytes = 0;          // page-rounded, as gguf_lite's was (the wrap and madvise take this)
    size_t file_bytes = 0;
    std::map<std::string, ModelTensor> tensors;
    std::map<std::string, std::string> meta_str;
    std::map<std::string, double> meta_num;
    const ModelTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    bool open(const std::string& p, std::string& err);
    ~ModelFile() = default;   // src_ - and with it the mapping the reader holds - goes here

private:
    std::unique_ptr<saguaro::artifact::GgufSource> src_;
};

inline bool ModelFile::open(const std::string& p, std::string& err) {
    path = p;
    auto src = saguaro::artifact::GgufSource::create(p, err);
    if (!src) return false;
    // The shard that was opened. gguf_lite mapped the file it was given and saw that file's tensors, and the
    // window addresses every tensor inside the one wrapped mapping, so the container keeps that single-shard
    // view even when the path belongs to a split model.
    size_t want = 0;
    for (size_t i = 0; i < src->shard_count(); ++i)
        if (src->shard_path(i) == p) { want = i; break; }
    saguaro::artifact::ShardMapping sm;
    if (!src->map_shard(want, sm)) {
        err = src->error();
        return false;
    }
    const std::string opened = src->shard_path(want);   // copied before the move below
    src_ = std::move(src);
    // The mapping is the reader's, read-only (MAP_PRIVATE, PROT_READ); the engine treats it as read-only too
    // (it only ever reads through it), so the const comes off exactly as gguf_lite's void* mmap pointer had.
    map = const_cast<void*>(static_cast<const void*>(sm.base));
    file_bytes = (size_t) sm.file_bytes;
    const size_t page = (size_t) getpagesize();
    map_bytes = (file_bytes + page - 1) / page * page;
    for (const auto& r : src_->tensors()) {
        if (r.file != opened) continue;   // (a split: only the opened shard's tensors, as gguf_lite saw)
        ModelTensor t;
        t.name = r.name;
        t.shape = r.shape;
        t.type = (int) r.type;
        t.offset = sm.data_start + r.offset;   // file-relative, as gguf_lite's were
        t.bytes = r.bytes;
        tensors[t.name] = std::move(t);
    }
    for (const auto& [k, v] : src_->metadata()) {
        if (v.kind == saguaro::artifact::MetaValue::STRING) meta_str[k] = v.s;
        else if (v.is_num()) meta_num[k] = v.num();
        // arrays: dropped, as gguf_lite dropped them (the engine reads none from this file)
    }
    return true;
}

}  // namespace strata::metal_engine