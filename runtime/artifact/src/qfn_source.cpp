// runtime/artifact/src/qfn_source.cpp - QfnSource: artifact::Source over the QFN pack folder.
//
// It reads the folder `strata generate --pack DIR` reads today - index.txt beside dense.bin / embd.bin /
// experts.bin / extra.bin - the same way the engine's WeightTable does: the same 19-field row format (the
// sscanf below is weights.cpp's, field for field, because a row that parses differently here would name a
// different byte offset there), the same file-id-to-name mapping (weights.cpp's file_name()), the same
// refusals (no header or no rows, a row that does not parse).  What it hands back is the pack's own bytes at
// the row's src_off/src_bytes - unconverted; the engine's plane widening and bf16 re-rounding are its
// business, not this interface's.
//
// It does not include or call the engine's loader: WeightTable::load uploads to a device arena, which a CPU
// leaf has neither nor should, and P8 item 3 switches no engine.  The two readers' agreement is pinned by
// qfn_source_test.cpp, which runs the engine's weights.cpp against the gpu::fake shim on a tiny fixture pack.
#include "saguaro/artifact/qfn_source.hpp"

#include "file_map.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace saguaro::artifact {
namespace {

// The engine's file-id-to-name mapping, weights.cpp's file_name(): index.txt's `file` column names the pack
// file a tensor's bytes live in.
const char* pack_file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors the base pack quantized
        default: return nullptr;
    }
}

// The index's `kind` column, spelled as tools/pack_index.py and tools/iq_pack.py write it: 0-3 are the
// engine's WeightKind set, 4/5 a native pack's bf16/f16 stored as the GGUF stores it (the engine folds them
// into 1/3 with a raw-16-bit flag at load; this interface reports the pack's own number).
const char* kind_name(int kind) {
    switch (kind) {
        case 0: return "verbatim";
        case 1: return "bf16_in_f32";
        case 2: return "f32";
        case 3: return "f16_in_f32";
        case 4: return "bf16";
        case 5: return "f16";
        default: return "?";
    }
}

struct Row {
    std::string name;
    int file = 0;
    int kind = 0;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    // The engine's conversion fields.  This reader performs no conversion, but the row has to carry all
    // nineteen for the format below to be the one the engine reads, so they are parsed (and kept) as-is.
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0, act_kind = 0;
};

using Maps = std::map<std::string, std::unique_ptr<FileMap>>;

// The mapping of the pack file `name`, opened on first use and cached in `maps`.  Null and err when it
// cannot be opened.  A free function over the cache rather than an Impl method, so the helpers below never
// name QfnSource's private nested type.
const FileMap* open_map(Maps& maps, const std::filesystem::path& dir, const std::string& name, std::string& err) {
    auto it = maps.find(name);
    if (it == maps.end() || it->second == nullptr) {
        auto m = std::make_unique<FileMap>();
        const bool ok = m->open(dir / name, err);
        maps[name] = std::move(m);
        it = maps.find(name);
        if (!ok) return nullptr;
    }
    return it->second.get();
}

// The tensor's file mapping plus its in-file offset and payload length, or nullptr (and err) when the tensor
// is unknown, has no bytes in the pack, is a shape-only row the engine refuses (code_bits != 0 with no dst
// bytes - weights.cpp's load refuses the whole pack on it, src bytes or not), or the range [at, at+n) lies
// outside the payload or the file.
const FileMap* payload(const std::map<std::string, size_t>& index, const std::vector<TensorRef>& refs,
                       const std::vector<Row>& rows, Maps& maps, const std::filesystem::path& dir,
                       const std::string& name, uint64_t at, size_t n, uint64_t& offset_out, uint64_t& bytes_out,
                       std::string& err) {
    const auto it = index.find(name);
    if (it == index.end()) {
        err = "qfn-pack: no such tensor " + name;
        return nullptr;
    }
    const TensorRef& t = refs[it->second];
    if (t.bytes == 0) {
        err = "qfn-pack: " + name +
              " has no bytes in the pack (a shape-only row: the engine serves it from the GGUF)";
        return nullptr;
    }
    if (rows[it->second].code_bits != 0 && rows[it->second].dst_bytes == 0) {
        err = "qfn-pack: " + name +
              " is a shape-only row (the pack holds it only in its GGUF form; the engine serves it from there)";
        return nullptr;
    }
    if (at > t.bytes || n > t.bytes - at) {
        err = "qfn-pack: read of " + std::to_string(n) + " B at " + std::to_string(at) + " is outside " + name +
              "'s " + std::to_string(t.bytes) + " B payload";
        return nullptr;
    }
    const FileMap* m = open_map(maps, dir, t.file, err);
    if (m == nullptr) return nullptr;
    if (t.offset > m->size() || at > m->size() - t.offset || n > m->size() - t.offset - at) {
        err = "qfn-pack: " + name + "'s payload does not lie inside " + t.file;
        return nullptr;
    }
    offset_out = t.offset;
    bytes_out = t.bytes;
    return m;
}

}  // namespace

struct QfnSource::Impl {
    std::filesystem::path dir;
    std::vector<TensorRef> refs;              // the index's rows, in order
    std::vector<Row> rows;                    // the parsed index rows, parallel to refs
    std::map<std::string, size_t> index;      // name -> position in refs
    std::vector<std::string> identity_files;  // index.txt, then each referenced file in first-appearance order
    Maps maps;                                // lazy per-file mapping, for read() and map() alike
};

// Defined here, where Impl is complete, so the pimpl's unique_ptr can destroy it.  It is also the class's
// key function (the first non-inline virtual), so this is where the vtable is emitted.
QfnSource::~QfnSource() = default;

std::unique_ptr<QfnSource> QfnSource::create(const std::filesystem::path& pack_dir, std::string& err) {
    auto src = std::unique_ptr<QfnSource>(new QfnSource());
    src->impl_ = std::make_unique<QfnSource::Impl>();
    QfnSource::Impl& im = *src->impl_;
    im.dir = pack_dir;

    const std::string index_path = (pack_dir / "index.txt").string();
    std::FILE* idx = std::fopen(index_path.c_str(), "rb");
    if (idx == nullptr) {
        err = "qfn-pack: cannot open " + index_path;
        return nullptr;
    }

    uint64_t pool = 0;
    int align = 0;
    int tensors = 0;
    bool have_header = false;
    std::vector<Row> rows;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) {
                pool = p;
                align = a;
                tensors = t;
                have_header = true;
            }
            continue;
        }
        Row r;
        char name[256] = {0};
        // The engine's row format, field for field (weights.cpp's WeightTable::load).  A name with a space
        // would break the parse, which is why this refuses rather than takes what it got: a row that parsed
        // differently here would name a different byte offset there.
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64
                                      " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &r.kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            err = "qfn-pack: index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            std::fclose(idx);
            return nullptr;
        }
        r.name = name;
        rows.push_back(r);
    }
    std::fclose(idx);
    (void) align;    // the engine's arena compaction uses it; a read-only reader has no arena
    (void) tensors;  // the engine does not check the row count against it either; parity keeps that

    if (!have_header || pool == 0 || rows.empty()) {
        err = "qfn-pack: index.txt has no header or no rows";
        return nullptr;
    }

    im.identity_files.push_back(index_path);
    for (const Row& r : rows) {
        const char* fn = pack_file_name(r.file);
        if (fn == nullptr) {
            err = "qfn-pack: " + r.name + ": index.txt names file " + std::to_string(r.file) +
                  ", which is not a pack file";
            return nullptr;
        }
        TensorRef t;
        t.name = r.name;
        t.type = (uint32_t) r.kind;
        t.type_name = kind_name(r.kind);
        t.shape = r.ne1 > 0 ? std::vector<uint64_t>{(uint64_t) r.ne0, (uint64_t) r.ne1}
                            : std::vector<uint64_t>{(uint64_t) r.ne0};
        t.offset = r.src_off;
        t.bytes = r.src_bytes;
        t.file = fn;
        im.index.emplace(t.name, im.refs.size());
        im.refs.push_back(std::move(t));
        const std::string path = (pack_dir / fn).string();
        if (std::find(im.identity_files.begin(), im.identity_files.end(), path) == im.identity_files.end())
            im.identity_files.push_back(path);
    }
    im.rows = std::move(rows);
    return src;
}

std::vector<TensorRef> QfnSource::tensors() const { return impl_->refs; }

const TensorRef* QfnSource::find(std::string_view name) const {
    const auto it = impl_->index.find(std::string(name));
    return it == impl_->index.end() ? nullptr : &impl_->refs[it->second];
}

bool QfnSource::read(const TensorRef& t, uint64_t at, void* buf, size_t n) {
    uint64_t offset = 0, bytes = 0;
    const FileMap* m = payload(impl_->index, impl_->refs, impl_->rows, impl_->maps, impl_->dir, t.name, at, n,
                               offset, bytes, err_);
    if (m == nullptr) return false;
    std::memcpy(buf, m->base() + offset + at, n);
    return true;
}

bool QfnSource::read(std::string_view name, uint64_t at, void* buf, size_t n) {
    const TensorRef* t = find(name);
    if (t == nullptr) {
        err_ = "qfn-pack: no such tensor " + std::string(name);
        return false;
    }
    return read(*t, at, buf, n);
}

bool QfnSource::map(const TensorRef& t, MappedView& out) {
    uint64_t offset = 0, bytes = 0;
    const FileMap* m = payload(impl_->index, impl_->refs, impl_->rows, impl_->maps, impl_->dir, t.name, 0,
                               (size_t) t.bytes, offset, bytes, err_);
    if (m == nullptr) return false;
    out.base = m->base();
    out.file_offset = offset;
    out.size = bytes;
    return true;
}

bool QfnSource::identity(uint64_t& out, std::string& err) const {
    if (!files_identity(impl_->identity_files, out, err)) {
        err_ = err;
        return false;
    }
    return true;
}

}  // namespace saguaro::artifact