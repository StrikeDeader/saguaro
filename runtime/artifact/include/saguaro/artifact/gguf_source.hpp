// runtime/artifact/include/saguaro/artifact/gguf_source.hpp - GgufSource: artifact::Source over a plain
// GGUF, single or split (PLAN-migration P8 item 3; ref/ARCH-saguaro.md section 11's GgufSource).
//
// It WRAPS the reader the QFN engine already uses for GGUF - strata::GgufModel / strata::GgufFile in
// engines/qfn/include/saguaro_qfn/artifact/gguf_reader.hpp (mmap, multi-shard via gguf_split_paths, the split-key
// validation) - and adds no parsing of its own: the tensor list, the offsets and the bytes are the wrapped
// reader's.  The wrap sits behind a pimpl so this header, and every consumer that includes it, needs nothing
// from engines/qfn on its include path; the engine's headers are seen only by gguf_source.cpp.
//
// P8 item 5 (the Metal GGUF readers onto this one) extends GgufSource - not the Source interface, which
// stays the dense-tensor + identity slice - with the three things the Metal engines read from their GGUF
// files and Source does not carry: the metadata (MetaValue, every kind the wrapped reader parses), the
// shards (shard_count / shard_path / map_shard), and each shard's whole mapping with its data-section
// start (ShardMapping) - what a backend that wraps one buffer per file and addresses tensors by file
// offset needs.  All three relist what the wrapped reader already holds; none parses.
#pragma once

#include "saguaro/artifact/source.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::artifact {

/// A GGUF metadata value as the wrapped reader holds it (PLAN-migration P8 item 5).  The kinds are GGUF's
/// value-type numbers (strata's MetaType, the same numbers llama.cpp writes); `u` carries the integer
/// payloads (signed kinds sign-extended, bools as 0 / 1), `f` the float payloads, `s` the strings.  An
/// array carries its element kind, the TRUE count and the reader's item sample - the wrapped reader keeps
/// at most 64 items of any array (its cap), so a consumer that needs every item of a long array reads it
/// elsewhere; `count` is always exact.
struct MetaValue {
    enum Kind : uint32_t {
        U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
        STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12
    };
    Kind kind = U32;
    uint64_t u = 0;                ///< integer payloads (signed kinds sign-extended; bools 0 / 1)
    double f = 0;                  ///< float payloads (F32 / F64)
    std::string s;                 ///< string payloads
    Kind elem = U32;               ///< arrays: the element kind
    uint64_t count = 0;            ///< arrays: the true length (items may hold less - the reader's sample)
    std::vector<MetaValue> items;  ///< arrays: the reader's sample (at most 64 entries)

    bool is_num() const { return kind != STRING && kind != ARRAY; }
    bool is_array() const { return kind == ARRAY; }
    /// The value as a double, signed kinds sign-aware (the old Metal parsers' num() semantics; the same
    /// precision loss as theirs for integers beyond 2^53).
    double num() const {
        switch (kind) {
            case F32: case F64: return f;
            case I8: return (double) (int8_t) u;
            case I16: return (double) (int16_t) u;
            case I32: return (double) (int32_t) u;
            case I64: return (double) (int64_t) u;
            default: return (double) u;
        }
    }
    uint64_t as_u64() const { return u; }
};

/// One shard's whole read-only mapping and where its tensor data section starts: what a backend that
/// wraps one buffer per file and addresses tensors by file offset needs (the Metal engines wrap each
/// shard as one MTLBuffer; a tensor's file offset is `data_start + its TensorRef.offset`).  `base` /
/// `bytes` are the mapping (the whole file); `file_bytes` the file's exact size; `data_start` the
/// offset the data section starts at - the header's end rounded up to general.alignment.
struct ShardMapping {
    const uint8_t* base = nullptr;
    uint64_t bytes = 0;
    uint64_t file_bytes = 0;
    uint64_t data_start = 0;
};

class GgufSource : public Source {
public:
    ~GgufSource() override;

    /// Open the GGUF model `any_shard` belongs to: a split model's ANY shard opens it with all of its
    /// siblings (strata::gguf_split_paths' contract - the metadata shard first, a missing shard an error),
    /// a plain file opens as the one-shard model it is.  Null and `err` on any failure the wrapped reader
    /// reports (a bad magic, a version it does not read, a split whose keys disagree), its message converted
    /// - no exception crosses this boundary (ARCH section 12).
    static std::unique_ptr<GgufSource> create(const std::filesystem::path& any_shard, std::string& err);

    const char* kind() const override { return "gguf"; }
    std::vector<TensorRef> tensors() const override;
    const TensorRef* find(std::string_view name) const override;
    bool read(const TensorRef& t, uint64_t at, void* buf, size_t n) override;
    bool read(std::string_view name, uint64_t at, void* buf, size_t n) override;
    bool map(const TensorRef& t, MappedView& out) override;
    bool identity(uint64_t& out, std::string& err) const override;
    const std::string& error() const override { return err_; }

    /// The model's metadata (shard 0 of a split model carries it, as strata's reader assumes; for a single
    /// file, that file's).  Keys are the writer's; values exactly what the wrapped reader parsed.
    const std::map<std::string, MetaValue>& metadata() const;
    /// One metadata value by key, or nullptr when the file has no such key.
    const MetaValue* meta(std::string_view key) const;

    /// The number of shards (1 for an unsplit model) and shard i's path (empty on a bad index).
    size_t shard_count() const;
    const std::string& shard_path(size_t i);
    /// Map shard i (lazily, kept like the per-tensor map()'s) and hand back its whole mapping and data
    /// start.  False on an index past the last shard or an open failure; error() says which.
    bool map_shard(size_t i, ShardMapping& out);

private:
    GgufSource() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::string err_;
};

}  // namespace saguaro::artifact