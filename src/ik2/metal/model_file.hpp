// src/ik2/metal/model_file.hpp - the Metal engine's model-file container (PLAN-p8 item 5, the IK2 half).
//
// Before this the engine read its GGUF through gguf_ik2.hpp's ik2::gguf::File - the Metal tree's own parser. The
// parser is frozen at tests/ref/ (step 2c): the file is read by the shared artifact reader
// (saguaro::artifact::GgufSource - the strata GGUF reader wrapped behind artifact::Source), and what remains here
// is the engine's OWN container, mirroring gguf_ik2's view field for field so every call site stays mechanical:
// ModelValue carries the .num / .str / .items / .is_array() the config reads (parse_config's sliding_window_pattern
// is an array), ModelTensor the .ne / .off / .elements() the weights are addressed by, and ModelFile the
// .get / .info / .data_of / .mapped / .mapped_bytes / .mapped_offset the engine and the drafter call.
//
// Offsets stay DATA-RELATIVE exactly as gguf_ik2's Tensor.off was (from the data section's start, not the file's):
// data_of(ti) is the mapping's data-section base plus ti.off, and mapped_offset(ti) is data_start plus ti.off.
// (This is the one place the two Metal parsers differ - QM's gguf_lite was file-relative - so the IK2 container
// keeps gguf_ik2's convention and the engine's byte addressing is unchanged.) mapped_bytes() is the file's exact
// size, as gguf_ik2's was (gguf_lite's was page-rounded; this is not that).
//
// tests/ik2_gguf_parity_test.cpp pins the reader this container is fed by (GgufSource) against the frozen
// gguf_ik2 on a fixture (the container itself: ik2_metal_engine_test end to end): same tensor names / shapes /
// types / data-relative offsets / byte counts / payload bytes, same metadata (every kind gguf_ik2's rd_val reads),
// same file size and data-section start.  Disclosed deltas (REPORT): a metadata value of u64 / i64 / f64 - which
// gguf_ik2's rd_val cannot read at all - now lists (the reader's superset); an array longer than the reader's
// 64-item sample keeps its exact count but only the first 64 items here (the engine's sliding_window_pattern is
// within that); a split model's LATER shard handed to open() sees shard 0's metadata (the reader's model-level
// metadata() is shard 0's), though its tensors stay that shard's; a tensor of an unknown block geometry lists with
// bytes = 0 instead of being refused at open (the engine checks row_bytes and refuses such a type itself).
#pragma once

#include "saguaro/artifact/gguf_source.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ik2 {
namespace metal {

// The ggml type ids the engine names without mref's table (ik2_metal_ref.hpp carries kQ8_0 / kNVFP4 / the K
// types, brought in by the engine's `using mref::...`; these three are the float types host_f32 accepts and
// gguf_ik2 spelled gguf::kF32 / kF16 / kBF16).  Deliberately NOT kQ8_0 / kNVFP4 here - those would collide with
// the engine's `using mref::kQ8_0; using mref::kNVFP4;`.
constexpr int kF32 = 0, kF16 = 1, kBF16 = 30;

// gguf_ik2's Value, field for field: the kind is the GGUF value-type number, the scalars (and bools as 0 / 1)
// the sign-aware .num, the strings .str, the arrays .items (each item a ModelValue of the element kind).
struct ModelValue {
    int type = -1;                       // ggml_type: 0 u8 .. 6 f32, 7 bool, 8 string, 9 array
    double num = 0.0;                    // scalars (bools as 0 / 1)
    std::string str;                     // strings
    std::vector<ModelValue> items;       // arrays (of scalars or strings)
    bool is_array() const { return type == 9; }
    double as_num() const { return num; }
    uint64_t as_u64() const { return (uint64_t) num; }
};

// gguf_ik2's Tensor, field for field.  `off` is from the start of the data section (data-relative), as before.
struct ModelTensor {
    std::string name;
    std::vector<uint64_t> ne;            // ggml order: ne[0] is the contiguous dimension
    int type = -1;
    uint64_t off = 0;                    // from the start of the data section
    uint64_t bytes = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
};

class ModelFile {
public:
    // The one load boundary: open the GGUF `p` belongs to through the shared reader and take the single-shard
    // view gguf_ik2 gave (the file's own tensors, its metadata).  False and `err` on any failure the reader
    // reports; no exception crosses this boundary.
    bool open(const std::string& p, std::string& err);
    ~ModelFile() = default;   // src_ - and with it the mapping the reader holds - goes here

    const ModelValue* get(const std::string& key) const {
        auto it = meta.find(key);
        return it == meta.end() ? nullptr : &it->second;
    }
    const ModelTensor* info(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    // a tensor's bytes in the mapping (the data section's start plus its data-relative offset)
    const uint8_t* data_of(const ModelTensor& ti) const { return data_ + ti.off; }
    const void* mapped() const { return map_; }
    size_t mapped_bytes() const { return file_bytes_; }
    size_t mapped_offset(const ModelTensor& ti) const { return (size_t) (data_start_ + ti.off); }

    std::string path;
    std::map<std::string, ModelValue> meta;
    std::map<std::string, ModelTensor> tensors;

private:
    std::unique_ptr<saguaro::artifact::GgufSource> src_;
    const uint8_t* map_ = nullptr;       // the opened shard's read-only mapping (the reader's; lives as long as this)
    const uint8_t* data_ = nullptr;      // map_ + data_start_: the data section's start
    uint64_t data_start_ = 0;
    size_t file_bytes_ = 0;
};

namespace detail {
// The reader's MetaValue as gguf_ik2's Value: the kind is the type number, a string its .str, an array its
// items (recursively, the reader's sample), a scalar its sign-aware .num.
inline ModelValue model_value(const saguaro::artifact::MetaValue& m) {
    ModelValue v;
    v.type = (int) m.kind;
    if (m.kind == saguaro::artifact::MetaValue::STRING) {
        v.str = m.s;
    } else if (m.is_array()) {
        v.items.reserve(m.items.size());
        for (const auto& it : m.items) v.items.push_back(model_value(it));
    } else {
        v.num = m.num();
    }
    return v;
}
}  // namespace detail

inline bool ModelFile::open(const std::string& p, std::string& err) {
    path = p;
    auto src = saguaro::artifact::GgufSource::create(p, err);
    if (!src) return false;
    // The shard that was opened.  gguf_ik2 mapped the file it was given and saw that file's tensors, so the
    // container keeps that single-shard view even when the path belongs to a split model.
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
    map_ = sm.base;
    file_bytes_ = (size_t) sm.file_bytes;
    data_start_ = sm.data_start;
    data_ = map_ + data_start_;
    for (const auto& r : src_->tensors()) {
        if (r.file != opened) continue;   // (a split: only the opened shard's tensors, as gguf_ik2 saw)
        ModelTensor t;
        t.name = r.name;
        t.ne = r.shape;
        t.type = (int) r.type;
        t.off = r.offset;                 // data-relative, as gguf_ik2's Tensor.off was
        t.bytes = r.bytes;
        tensors[t.name] = std::move(t);
    }
    for (const auto& [k, v] : src_->metadata()) meta[k] = detail::model_value(v);
    return true;
}

}  // namespace metal
}  // namespace ik2