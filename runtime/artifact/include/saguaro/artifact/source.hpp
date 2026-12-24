// runtime/artifact/include/saguaro/artifact/source.hpp - artifact::Source, the one artifact reader
// (PLAN-migration P8 item 3; ref/ARCH-saguaro.md section 11).
//
// One interface over the model containers: open a GGUF (single or split) or a QFN pack folder, list its
// tensors with type/shape/offset, read a byte range of a tensor into a caller buffer, map the file a tensor
// lives in when the backend can, and take the content identity of the files for a session key.  The engines
// keep their own readers until each engine's own switch-over job (P8 item 3 delivers the interface and the
// first two adapters - GgufSource, QfnSource - and nothing else; no engine is switched to it yet).
//
// The rules every adapter follows:
//   * No exceptions cross these boundaries (ARCH section 12): a failure is a false return plus a message.
//   * Bytes are the container's own - a read hands back exactly what the file holds, with no conversion.
//     What the pack's bytes MEAN (the engine's plane widening, the bf16 re-rounding) is the engine's
//     business, not this interface's.
//   * identity() is content, not location: the same bytes under another path keep the identity, which is
//     what a session key needs (the engine's own session fingerprint samples size + head/tail the same way,
//     engines/qfn/src/core/conversation_file.cpp's session_model_fingerprint).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::artifact {

/// One tensor of the artifact: what Source lists and read() addresses.
///
/// `type` is the container's own type id - for a GGUF, the ggml type number (strata's ggml_type_name spellings
/// it); for a QFN pack, the index.txt `kind` as the pack writes it (0..5).  `type_name` is its printable
/// form.  `offset`/`bytes` address the tensor's payload inside `file`: for a GGUF, a byte offset from the
/// shard's data section; for a QFN pack, a byte offset inside the named .bin file (the index's `src_off`,
/// the pack's own bytes - not the engine arena's `dst_off`).  `bytes` is 0 when the container cannot state
/// the payload's length (a GGUF tensor of an unknown block geometry); read() refuses such a tensor rather
/// than guessing a bound.  `shape` is in the container's order - GGUF: dim 0 varies fastest; a QFN pack:
/// {ne0, ne1} with ne0 the contiguous axis, the same convention.
struct TensorRef {
    std::string name;
    uint32_t type = 0;
    std::string type_name;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    std::string file;   ///< GGUF: the shard's path; a QFN pack: a file name inside the pack folder
};

/// A read-only mapping of the file a tensor lives in, for a backend that can map (Source::map).
/// `base` is the mapping's start (the whole file is mapped); the tensor's payload is
/// `base + file_offset .. + size`.  The mapping lives as long as the Source that handed it out.
struct MappedView {
    const uint8_t* base = nullptr;
    uint64_t file_offset = 0;
    uint64_t size = 0;   ///< the payload's bytes (the mapping covers at least this many from file_offset)

    const uint8_t* at(uint64_t n) const { return base + file_offset + n; }
};

/// One artifact reader.  Implementations are adapters over a container the tree already reads
/// (GgufSource over strata's GGUF reader, QfnSource over the QFN pack folder); they add no decoding of
/// their own.  Not thread-safe unless an adapter says so - as today's readers, one thread at a time.
class Source {
public:
    virtual ~Source() = default;
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    /// The container this Source reads: "gguf" or "qfn-pack".
    virtual const char* kind() const = 0;

    /// Every tensor, in container order (GGUF: shard order, then directory order; a QFN pack: index order).
    virtual std::vector<TensorRef> tensors() const = 0;

    /// The tensor named `name`, or nullptr.  Names are unique per container (the GGUF reader refuses a
    /// duplicate at open; a QFN pack's index is one row per tensor).
    virtual const TensorRef* find(std::string_view name) const = 0;

    /// Copy `n` bytes of the tensor's payload, starting `at` bytes into it, into the caller's buffer.
    /// False (and error()) when the tensor is unknown, its length is unstated, or the range lies outside
    /// the payload or the file.  The bytes are the container's own, unconverted.
    virtual bool read(const TensorRef& t, uint64_t at, void* buf, size_t n) = 0;
    virtual bool read(std::string_view name, uint64_t at, void* buf, size_t n) = 0;

    /// Map the file `t` lives in read-only, when the backend can (a QFN pack file, a GGUF shard).  False
    /// (and error()) when the mapping is not available; `out` then holds nothing.  The mapping lives as
    /// long as this Source.
    virtual bool map(const TensorRef& t, MappedView& out) = 0;

    /// The content identity of the files this Source reads, for a session key (PERS-2's model identity
    /// comes from the manifest once SGPK lands; until then the bytes themselves are the identity).  False
    /// (and `err`) when a file cannot be read or sized.  Sampled, not whole-file: a 34 GB shard costs the
    /// same as a 4 KB index (the engine's pack hash samples the same way - expert_source.cpp's
    /// hash_sampled_file), and the same bytes under another path give the same identity.
    virtual bool identity(uint64_t& out, std::string& err) const = 0;

    /// The last failure's message (every false return above sets it).
    virtual const std::string& error() const = 0;

protected:
    Source() = default;   // abstract interface: instantiated only through an adapter
};

/// Open the artifact at `path`: a GGUF file (a split model's ANY shard - the siblings are opened with it,
/// strata::gguf_split_paths' contract) or a QFN pack folder (a directory whose index.txt the engine's
/// loader reads).  Null and `err` when the path is neither - the sniff reads the GGUF magic and the folder's
/// index.txt, nothing else; the SGPK / .strata / DSE1 / HYE1 sniffs come with their adapters (P8 item 3's
/// follow-ups, P8 item 4's SGPK writer).
std::unique_ptr<Source> open(const std::filesystem::path& path, std::string& err);

/// The content identity of `paths`, in order: per file, its size and a 64 KiB sample of its head, middle
/// and tail (hash_sampled_file's shape), folded into one FNV-1a 64 under a domain tag.  False (and `err`)
/// when a file cannot be opened, sized or read - a missing file is an error, not a zero (the identity of
/// "whatever is there now" must not survive a deletion).
bool files_identity(const std::vector<std::string>& paths, uint64_t& out, std::string& err);

}  // namespace saguaro::artifact