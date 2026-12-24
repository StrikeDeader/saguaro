// runtime/artifact/src/gguf_source.cpp - GgufSource: artifact::Source over a plain GGUF, single or split.
//
// The only piece of the artifact library that sees the engine's headers: it wraps strata::GgufModel (the
// QFN engine's own multi-shard GGUF reader - mmap, gguf_split_paths, the split-key validation) behind a
// pimpl, so neither this translation unit's engine includes nor the wrapped reader's errors reach a
// consumer.  The reader is a generated header (scripts/split_artifact.py) and is not edited here: the
// adapter adds no parsing, it relists and re-reads what the reader already holds.
#include "saguaro/artifact/gguf_source.hpp"

#include "file_map.hpp"

#include "saguaro_qfn/artifact/gguf_reader.hpp"

#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace saguaro::artifact {

struct GgufSource::Impl {
    std::unique_ptr<strata::GgufModel> model;   // the wrapped reader: every shard, opened and validated
    std::vector<TensorRef> refs;                // the flat tensor list, container order (shard, then directory)
    std::map<std::string, size_t> index;        // name -> position in refs (GGUF names are unique per model)
    std::vector<std::string> shard_paths;       // identity's file list, in shard order
    std::vector<std::unique_ptr<FileMap>> maps; // lazy per-shard mapping for map(), indexed by shard
    std::map<std::string, MetaValue> meta_;     // shard 0's metadata (a split model's metadata lives there),
                                                // converted once at open so metadata() / meta() parse nothing
};

// Defined here, where Impl is complete, so the pimpl's unique_ptr can destroy it.  It is also the class's
// key function (the first non-inline virtual), so this is where the vtable is emitted.
GgufSource::~GgufSource() = default;

namespace {
// The wrapped reader's value relisted as this library's own.  No parsing: the kinds are the same GGUF value
// type numbers, and the payloads move over as the reader holds them (signed integers sign-extended, floats
// as doubles, an array's count exact and its items the reader's sample).
MetaValue convert_meta(const strata::MetaValue& v) {
    MetaValue m;
    m.kind = (MetaValue::Kind) v.type;
    m.u = v.u;
    m.f = v.f;
    m.s = v.s;
    m.elem = (MetaValue::Kind) v.elem;
    m.count = v.count;
    m.items.reserve(v.items.size());
    for (const strata::MetaValue& e : v.items) m.items.push_back(convert_meta(e));
    return m;
}
}  // namespace

std::unique_ptr<GgufSource> GgufSource::create(const std::filesystem::path& any_shard, std::string& err) {
    auto src = std::unique_ptr<GgufSource>(new GgufSource());
    src->impl_ = std::make_unique<GgufSource::Impl>();
    try {
        const std::vector<std::string> paths = strata::gguf_split_paths(any_shard.string());
        src->impl_->model = std::make_unique<strata::GgufModel>(paths);
        const strata::GgufModel& m = *src->impl_->model;
        for (size_t s = 0; s < m.size(); ++s) {
            const strata::GgufFile& f = m.shard(s);
            src->impl_->shard_paths.push_back(f.path());
            for (const strata::TensorInfo& t : f.tensors()) {
                TensorRef r;
                r.name = t.name;
                r.type = t.type;
                r.type_name = strata::ggml_type_name(t.type);
                r.shape = t.shape;
                r.offset = t.offset;
                r.bytes = strata::tensor_payload_bytes(t);
                r.file = f.path();
                src->impl_->index.emplace(r.name, src->impl_->refs.size());
                src->impl_->refs.push_back(std::move(r));
            }
        }
        // Shard 0's metadata (a split model's metadata lives there; for an unsplit file, that file's own),
        // converted once so metadata() / meta() answer without touching the reader again.
        for (const auto& kv : m.meta().metadata()) src->impl_->meta_.emplace(kv.first, convert_meta(kv.second));
        src->impl_->maps.resize(m.size());
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    } catch (...) {
        err = "gguf: unknown error opening " + any_shard.string();
        return nullptr;
    }
    return src;
}

std::vector<TensorRef> GgufSource::tensors() const { return impl_->refs; }

const TensorRef* GgufSource::find(std::string_view name) const {
    const auto it = impl_->index.find(std::string(name));
    return it == impl_->index.end() ? nullptr : &impl_->refs[it->second];
}

namespace {
// The wrapped reader's tensor + its shard for `name`, or nullptr (and err) when unknown.  Takes the model
// and the index by reference rather than the Impl, which is GgufSource's private nested type.
const strata::TensorInfo* locate(const strata::GgufModel& model, const std::map<std::string, size_t>& index,
                                 const std::string& name, size_t& shard_out, std::string& err) {
    if (index.find(name) == index.end()) {
        err = "gguf: no such tensor " + name;
        return nullptr;
    }
    const strata::TensorInfo* ti = model.find(name, &shard_out);
    if (ti == nullptr) {
        err = "gguf: tensor " + name + " vanished from the model";
        return nullptr;
    }
    return ti;
}
}  // namespace

bool GgufSource::read(const TensorRef& t, uint64_t at, void* buf, size_t n) {
    size_t shard = 0;
    const strata::TensorInfo* ti = locate(*impl_->model, impl_->index, t.name, shard, err_);
    if (ti == nullptr) return false;
    // The bound is the reader's own, re-derived by name (review N1): the caller's ref bytes is not trusted,
    // so a forged or stale ref with inflated bytes cannot read past the real payload - the symmetry
    // QfnSource has by re-deriving offset/bytes from its own index.
    const uint64_t bytes = strata::tensor_payload_bytes(*ti);
    if (bytes == 0) {
        err_ = "gguf: " + t.name + " has no known byte count (an unknown block geometry); read refuses to guess a bound";
        return false;
    }
    if (at > bytes || n > bytes - at) {
        err_ = "gguf: read of " + std::to_string(n) + " B at " + std::to_string(at) + " is outside " + t.name + "'s " +
               std::to_string(bytes) + " B payload";
        return false;
    }
    if (!impl_->model->in_bounds(*ti, shard)) {
        err_ = "gguf: " + t.name + "'s payload does not lie inside its shard";
        return false;
    }
    const strata::GgufFile& f = impl_->model->shard(shard);
    std::memcpy(buf, f.tensor_data(*ti) + at, n);
    return true;
}

bool GgufSource::read(std::string_view name, uint64_t at, void* buf, size_t n) {
    const TensorRef* t = find(name);
    if (t == nullptr) {
        err_ = "gguf: no such tensor " + std::string(name);
        return false;
    }
    return read(*t, at, buf, n);
}

bool GgufSource::map(const TensorRef& t, MappedView& out) {
    size_t shard = 0;
    const strata::TensorInfo* ti = locate(*impl_->model, impl_->index, t.name, shard, err_);
    if (ti == nullptr) return false;
    // The view is the reader's own, re-derived by name (review N1): neither the caller's ref bytes nor its
    // offset is trusted, so a forged or stale ref cannot hand out a view past the real payload.
    const uint64_t bytes = strata::tensor_payload_bytes(*ti);
    const uint64_t offset = ti->offset;
    if (bytes == 0) {
        err_ = "gguf: " + t.name + " has no known byte count";
        return false;
    }
    const strata::GgufFile& f = impl_->model->shard(shard);
    if (!impl_->model->in_bounds(*ti, shard)) {
        err_ = "gguf: " + t.name + "'s payload does not lie inside its shard";
        return false;
    }
    if (impl_->maps[shard] == nullptr) {
        impl_->maps[shard] = std::make_unique<FileMap>();
        if (!impl_->maps[shard]->open(f.path(), err_)) return false;
    }
    const FileMap& m = *impl_->maps[shard];
    if (f.data_start() + offset + bytes > m.size()) {
        err_ = "gguf: " + t.name + "'s payload does not lie inside its mapping";
        return false;
    }
    out.base = m.base();
    out.file_offset = f.data_start() + offset;
    out.size = bytes;
    return true;
}

bool GgufSource::identity(uint64_t& out, std::string& err) const {
    if (!files_identity(impl_->shard_paths, out, err)) {
        err_ = err;
        return false;
    }
    return true;
}

const std::map<std::string, MetaValue>& GgufSource::metadata() const { return impl_->meta_; }

const MetaValue* GgufSource::meta(std::string_view key) const {
    const auto it = impl_->meta_.find(std::string(key));
    return it == impl_->meta_.end() ? nullptr : &it->second;
}

size_t GgufSource::shard_count() const { return impl_->model->size(); }

const std::string& GgufSource::shard_path(size_t i) {
    static const std::string kEmpty;
    if (i >= impl_->shard_paths.size()) {
        err_ = "gguf: no shard " + std::to_string(i) + " (the model has " + std::to_string(impl_->shard_paths.size()) + ")";
        return kEmpty;
    }
    return impl_->shard_paths[i];
}

bool GgufSource::map_shard(size_t i, ShardMapping& out) {
    if (i >= impl_->maps.size()) {
        err_ = "gguf: no shard " + std::to_string(i) + " (the model has " + std::to_string(impl_->maps.size()) + ")";
        return false;
    }
    if (impl_->maps[i] == nullptr) {
        impl_->maps[i] = std::make_unique<FileMap>();
        if (!impl_->maps[i]->open(impl_->shard_paths[i], err_)) return false;
    }
    const FileMap& m = *impl_->maps[i];
    const strata::GgufFile& f = impl_->model->shard(i);
    out.base = m.base();
    out.bytes = m.size();
    out.file_bytes = f.file_size();
    out.data_start = f.data_start();
    return true;
}

}  // namespace saguaro::artifact