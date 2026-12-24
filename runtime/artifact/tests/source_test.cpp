// runtime/artifact/tests/source_test.cpp - the artifact::Source CPU unit test (PLAN-migration P8 item 3;
// ref/ARCH-saguaro.md section 11).  No GPU, no CUDA, no engine, no model files: every GGUF is a tiny
// synthetic fixture written here (the gguf_fixture.hpp pattern - a header, metadata, a tensor directory and
// patterned payloads), and the bytes GgufSource reads are checked against the pattern the fixture wrote.
//
// It covers GgufSource (single shard and split, multi-shard), the open() factory's GGUF sniff, and
// files_identity().  QfnSource and the parity-with-the-engine's-reader proof are qfn_source_test.cpp.
#include "saguaro/artifact/source.hpp"
#include "saguaro/artifact/gguf_source.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using namespace saguaro::artifact;

namespace {

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        // The house temp root is $TMPDIR (the suite runs with TMPDIR=scratch, so fixtures stay inside the
        // worktree).  Resolved against the cwd when relative, created if missing, and never the system /tmp:
        // fs::temp_directory_path() throws on a relative TMPDIR under a build-dir cwd, and a fixture must not
        // leave the tree whatever way the test was launched.
        fs::path root;
        for (const char* var : {"TMPDIR", "TEMP", "TMP"}) {
            const char* v = std::getenv(var);
            if (v != nullptr && *v != '\0') {
                root = fs::path(v);
                break;
            }
        }
        if (root.empty()) root = fs::current_path();
        if (root.is_relative()) root = fs::current_path() / root;
        std::error_code ignored;
        fs::create_directories(root, ignored);
        path = root / ("artifact-source-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- a tiny synthetic GGUF v3 writer (the engines/qfn/tests/core/gguf_fixture.hpp pattern, self-contained)

struct Kv {
    std::string key;
    uint32_t type = 8;   // GGUF value type number (0 u8 .. 12 f64; 9 is an array)
    std::string s;
    uint64_t u = 0;      // integer payload (signed kinds stored sign-extended by the helpers below)
    double f = 0;        // float payload (f32 or f64 per `type`)
    uint32_t elem = 0;   // arrays: the element type number
    std::vector<Kv> items;   // arrays: the elements (key unused)
};
inline Kv kv_str(const std::string& k, const std::string& v) { return Kv{k, 8, v, 0, 0, 0, {}}; }
inline Kv kv_u16(const std::string& k, uint64_t v) { return Kv{k, 2, "", v, 0, 0, {}}; }
inline Kv kv_i32(const std::string& k, uint64_t v) { return Kv{k, 5, "", v, 0, 0, {}}; }
inline Kv kv_i8(const std::string& k, int64_t v) { return Kv{k, 1, "", (uint64_t) v, 0, 0, {}}; }
inline Kv kv_bool(const std::string& k, bool v) { return Kv{k, 7, "", (uint64_t) (v ? 1 : 0), 0, 0, {}}; }
inline Kv kv_u64(const std::string& k, uint64_t v) { return Kv{k, 10, "", v, 0, 0, {}}; }
inline Kv kv_i64(const std::string& k, int64_t v) { return Kv{k, 11, "", (uint64_t) v, 0, 0, {}}; }
inline Kv kv_f32(const std::string& k, double v) { return Kv{k, 6, "", 0, v, 0, {}}; }
inline Kv kv_f64(const std::string& k, double v) { return Kv{k, 12, "", 0, v, 0, {}}; }
inline Kv kv_array_i32(const std::string& k, const std::vector<int64_t>& vals) {
    Kv a;
    a.key = k;
    a.type = 9;
    a.elem = 5;
    for (int64_t x : vals) {
        Kv it;
        it.type = 5;
        it.u = (uint64_t) x;
        a.items.push_back(it);
    }
    return a;
}
inline Kv kv_array_str(const std::string& k, const std::vector<std::string>& vals) {
    Kv a;
    a.key = k;
    a.type = 9;
    a.elem = 8;
    for (const std::string& s : vals) {
        Kv it;
        it.type = 8;
        it.s = s;
        a.items.push_back(it);
    }
    return a;
}

// Append one metadata VALUE's PAYLOAD (no type number) to `b`.  A top-level value's type number is written
// by append_value below; an array's elements carry no type of their own - the array's single element type
// governs all of them - so array elements are written with this too.  Arrays recurse into their elements.
inline void append_payload(std::vector<uint8_t>& b, const Kv& k) {
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    switch (k.type) {
        case 0: { uint8_t v = (uint8_t) k.u; put(&v, 1); break; }
        case 1: { int8_t v = (int8_t) k.u; put(&v, 1); break; }
        case 2: { uint16_t v = (uint16_t) k.u; put(&v, 2); break; }
        case 3: { int16_t v = (int16_t) k.u; put(&v, 2); break; }
        case 4: { uint32_t v = (uint32_t) k.u; put(&v, 4); break; }
        case 5: { int32_t v = (int32_t) k.u; put(&v, 4); break; }
        case 6: { float v = (float) k.f; put(&v, 4); break; }
        case 7: { uint8_t v = k.u ? 1 : 0; put(&v, 1); break; }
        case 8: puts(k.s); break;
        case 10: put64(k.u); break;
        case 11: { int64_t v = (int64_t) k.u; put(&v, 8); break; }
        case 12: put(&k.f, 8); break;
        case 9: {  // array: element type, true count, then each element's payload (no per-element type)
            put32(k.elem);
            put64(k.items.size());
            for (const Kv& it : k.items) append_payload(b, it);
            break;
        }
        default: throw std::runtime_error("fixture: unsupported metadata type");
    }
}

// Append one top-level metadata value: its type number, then its payload.
inline void append_value(std::vector<uint8_t>& b, const Kv& k) {
    b.insert(b.end(), (const uint8_t*) &k.type, (const uint8_t*) &k.type + sizeof(k.type));
    append_payload(b, k);
}

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;   // 0 F32, 1 F16
    uint8_t seed = 1;
};

inline uint8_t pattern(uint8_t seed, uint64_t i) {
    return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu);
}

// The payload bytes of a tensor of this type/shape (F32: 4 B/elem, F16: 2 B/elem), whole blocks only.
inline uint64_t payload_bytes(const Tensor& t) {
    uint64_t elems = 1;
    for (uint64_t d : t.shape) elems *= d;
    return elems * (t.type == 0 ? 4 : 2);
}

struct Written {
    uint64_t data_start = 0;
    std::vector<uint64_t> offsets;   // per tensor, from data_start
    uint64_t size = 0;
};

inline Written write_gguf(const fs::path& path, const std::vector<Kv>& kv, const std::vector<Tensor>& ts) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(0x46554747u);   // magic
    put32(3);             // version
    put64(ts.size());
    put64(kv.size());
    for (const auto& k : kv) {
        puts(k.key);
        append_value(b, k);
    }
    Written w;
    std::vector<uint64_t> bytes;
    uint64_t at = 0;
    for (const auto& t : ts) {
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(at);
        w.offsets.push_back(at);
        bytes.push_back(payload_bytes(t));
        at = (at + bytes.back() + 31) / 32 * 32;
    }
    w.data_start = (b.size() + 31) / 32 * 32;
    b.resize((size_t) w.data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.resize((size_t) (w.data_start + w.offsets[i]), 0);
        for (uint64_t j = 0; j < bytes[i]; ++j) b.push_back(pattern(ts[i].seed, j));
    }
    w.size = b.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("fixture: cannot write " + path.string());
    return w;
}

// The bytes the fixture wrote for tensor i, for the read-back check.
std::vector<uint8_t> expected_bytes(const Tensor& t) {
    const uint64_t n = payload_bytes(t);
    std::vector<uint8_t> out((size_t) n);
    for (uint64_t j = 0; j < n; ++j) out[(size_t) j] = pattern(t.seed, j);
    return out;
}

// ---- GgufSource over a single shard

void test_single_shard(const fs::path& dir) {
    std::fprintf(stderr, "single shard:\n");
    const std::vector<Tensor> ts = {
        {"blk.0.attn_q.weight", {64, 8}, 0, 1},   // F32
        {"blk.0.ffn_gate.weight", {32}, 1, 2},    // F16
    };
    const Written w = write_gguf(dir / "single.gguf", {kv_str("general.architecture", "test")}, ts);
    (void) w;

    std::string err;
    auto src = GgufSource::create(dir / "single.gguf", err);
    check(src != nullptr, "create succeeds");
    if (!src) return;
    check(std::strcmp(src->kind(), "gguf") == 0, "kind is gguf");

    const std::vector<TensorRef> refs = src->tensors();
    check(refs.size() == 2, "two tensors listed");
    check(refs[0].name == "blk.0.attn_q.weight", "first name");
    check(refs[0].type == 0, "first type F32");
    check(refs[0].type_name == "F32", "first type_name");
    check(refs[0].shape.size() == 2 && refs[0].shape[0] == 64 && refs[0].shape[1] == 8, "first shape");
    check(refs[0].bytes == 64 * 8 * 4, "first byte count");
    check(refs[1].name == "blk.0.ffn_gate.weight" && refs[1].type == 1 && refs[1].bytes == 32 * 2, "second tensor");
    check(refs[0].file == (dir / "single.gguf").string(), "file is the shard path");

    const TensorRef* f = src->find("blk.0.attn_q.weight");
    check(f != nullptr && f->name == refs[0].name, "find locates the tensor");
    check(src->find("no.such.tensor") == nullptr, "find misses an unknown name");

    // read: the whole payload of each tensor, byte for byte against the pattern
    for (size_t i = 0; i < 2; ++i) {
        const std::vector<uint8_t> want = expected_bytes(ts[i]);
        std::vector<uint8_t> got(want.size());
        check(src->read(refs[i], 0, got.data(), got.size()), "read of " + refs[i].name);
        check(got == want, "read bytes match the fixture pattern (" + refs[i].name + ")");
        // a sub-range
        std::vector<uint8_t> sub(16);
        check(src->read(refs[i], 32, sub.data(), sub.size()), "sub-range read");
        bool sub_ok = true;
        for (size_t j = 0; j < sub.size(); ++j) sub_ok = sub_ok && sub[j] == want[32 + j];
        check(sub_ok, "sub-range bytes");
    }
    // read by name
    std::vector<uint8_t> byname(64 * 8 * 4);
    check(src->read("blk.0.attn_q.weight", 0, byname.data(), byname.size()), "read by name");
    check(byname == expected_bytes(ts[0]), "read-by-name bytes");

    // out-of-range and unknown reads refuse
    std::vector<uint8_t> tmp(16);
    check(!src->read(refs[0], refs[0].bytes, tmp.data(), tmp.size()), "read at the end refuses");
    check(!src->read(refs[0], 0, tmp.data(), refs[0].bytes + 1), "read past the end refuses");
    check(!src->read("no.such.tensor", 0, tmp.data(), tmp.size()), "read of an unknown tensor refuses");
    check(!src->error().empty(), "a refused read sets error()");

    // map: the payload sits at base + file_offset and matches
    MappedView mv;
    check(src->map(refs[0], mv), "map succeeds");
    check(mv.size == refs[0].bytes, "mapped size is the payload");
    check(mv.file_offset == w.data_start + refs[0].offset, "mapped file_offset is data_start + offset");
    const std::vector<uint8_t> want0 = expected_bytes(ts[0]);
    bool map_ok = true;
    for (size_t j = 0; j < want0.size(); ++j) map_ok = map_ok && *mv.at(j) == want0[j];
    check(map_ok, "mapped bytes match the fixture pattern");

    // identity: deterministic
    uint64_t id1 = 0, id2 = 0;
    check(src->identity(id1, err), "identity succeeds");
    check(src->identity(id2, err), "identity again");
    check(id1 == id2 && id1 != 0, "identity is stable");
}

// ---- GgufSource over a split model (two shards)

void test_split(const fs::path& dir) {
    std::fprintf(stderr, "split model:\n");
    const Tensor a0{"blk.0.a", {64}, 0, 10}, a1{"blk.0.b", {32}, 1, 11};
    const Tensor a2{"blk.1.a", {64}, 0, 12}, a3{"blk.1.b", {32}, 1, 13};
    // shard i (0-based) declares split.no = i; the file number is 1-based (the gguf_split_test convention)
    const std::vector<Kv> head = {kv_str("general.architecture", "test"), kv_u16("split.no", 0),
                                  kv_u16("split.count", 2), kv_i32("split.tensors.count", 4)};
    const std::vector<Kv> tail = {kv_u16("split.no", 1), kv_u16("split.count", 2),
                                  kv_i32("split.tensors.count", 4)};
    write_gguf(dir / "model-00001-of-00002.gguf", head, {a0, a1});
    write_gguf(dir / "model-00002-of-00002.gguf", tail, {a2, a3});

    std::string err;
    // opening EITHER shard opens the whole model
    auto src = GgufSource::create(dir / "model-00002-of-00002.gguf", err);
    check(src != nullptr, "create from shard 2 succeeds");
    if (!src) return;
    const std::vector<TensorRef> refs = src->tensors();
    check(refs.size() == 4, "all four tensors across both shards");
    const char* want_names[4] = {"blk.0.a", "blk.0.b", "blk.1.a", "blk.1.b"};
    bool order_ok = refs.size() == 4;
    for (size_t i = 0; i < refs.size() && order_ok; ++i) order_ok = refs[i].name == want_names[i];
    check(order_ok, "tensors list in shard order");
    check(refs[0].file == (dir / "model-00001-of-00002.gguf").string(), "shard-1 tensors name shard 1");
    check(refs[2].file == (dir / "model-00002-of-00002.gguf").string(), "shard-2 tensors name shard 2");

    // a tensor from each shard reads back its own pattern
    const Tensor ts[4] = {a0, a1, a2, a3};
    for (size_t i = 0; i < 4; ++i) {
        std::vector<uint8_t> got(payload_bytes(ts[i]));
        check(src->read(refs[i], 0, got.data(), got.size()), "read " + refs[i].name);
        check(got == expected_bytes(ts[i]), "split read bytes match (" + refs[i].name + ")");
    }
    // a missing shard is an error, not a partial model
    fs::remove(dir / "model-00002-of-00002.gguf");
    auto bad = GgufSource::create(dir / "model-00001-of-00002.gguf", err);
    check(bad == nullptr, "a missing shard refuses the model");
    check(!err.empty(), "the missing-shard error says so");
}

// ---- GgufSource metadata + shard accessors (PLAN-p8 item 5: the Metal readers' GGUF needs)

void test_metadata_and_shards(const fs::path& dir) {
    std::fprintf(stderr, "metadata + shards:\n");
    const std::vector<Tensor> ts = {{"blk.0.w", {32}, 0, 3}};   // one F32 tensor so data_start > 0
    const std::vector<Kv> kv = {
        kv_str("general.architecture", "test"),
        kv_i8("m.i8", -5),
        kv_u16("m.u16", 7),
        kv_i32("m.i32", (uint64_t) (int64_t) -123456),
        kv_f32("m.f32", 2.5),
        kv_bool("m.bool", true),
        kv_u64("m.u64", 1234567890123ULL),
        kv_i64("m.i64", -987654321),
        kv_f64("m.f64", 3.14159265358979),
        kv_array_i32("m.arr", {1, -2, 3}),
        kv_array_str("m.strs", {"alpha", "beta"}),
    };
    const Written w = write_gguf(dir / "meta.gguf", kv, ts);

    std::string err;
    auto src = GgufSource::create(dir / "meta.gguf", err);
    check(src != nullptr, "create succeeds");
    if (!src) return;

    // every kind round-trips through metadata() with the payload the writer put in
    const auto& md = src->metadata();
    check(md.count("general.architecture") == 1, "metadata lists the string key");
    {
        const MetaValue* v = src->meta("general.architecture");
        check(v != nullptr && v->kind == MetaValue::STRING, "string kind");
        check(v && v->s == "test", "string payload");
        check(v && !v->is_num() && !v->is_array(), "a string is neither num nor array");
    }
    {
        const MetaValue* v = src->meta("m.i8");
        check(v && v->kind == MetaValue::I8 && v->is_num(), "i8 kind / is_num");
        check(v && v->num() == -5.0, "i8 num() is sign-aware (-5)");
    }
    {
        const MetaValue* v = src->meta("m.u16");
        check(v && v->kind == MetaValue::U16 && v->as_u64() == 7 && v->num() == 7.0, "u16 payload");
    }
    {
        const MetaValue* v = src->meta("m.i32");
        check(v && v->kind == MetaValue::I32 && v->num() == -123456.0, "i32 num() is sign-aware");
    }
    {
        const MetaValue* v = src->meta("m.f32");
        check(v && v->kind == MetaValue::F32 && v->num() == 2.5, "f32 payload");
    }
    {
        const MetaValue* v = src->meta("m.bool");
        check(v && v->kind == MetaValue::BOOL && v->as_u64() == 1 && v->num() == 1.0, "bool payload");
    }
    {
        const MetaValue* v = src->meta("m.u64");
        check(v && v->kind == MetaValue::U64 && v->as_u64() == 1234567890123ULL, "u64 payload");
    }
    {
        const MetaValue* v = src->meta("m.i64");
        check(v && v->kind == MetaValue::I64 && v->num() == -987654321.0, "i64 num() is sign-aware");
    }
    {
        const MetaValue* v = src->meta("m.f64");
        check(v && v->kind == MetaValue::F64 && v->num() == 3.14159265358979, "f64 payload");
    }
    {
        const MetaValue* v = src->meta("m.arr");
        check(v && v->kind == MetaValue::ARRAY && v->is_array() && !v->is_num(), "array kind / is_array");
        check(v && v->elem == MetaValue::I32, "array element kind");
        check(v && v->count == 3 && v->items.size() == 3, "array true count and the sample");
        check(v && v->items.size() == 3 && v->items[0].num() == 1.0 && v->items[1].num() == -2.0 &&
                  v->items[2].num() == 3.0,
              "array items, sign-aware inside");
    }
    {
        const MetaValue* v = src->meta("m.strs");
        check(v && v->kind == MetaValue::ARRAY && v->elem == MetaValue::STRING && v->count == 2, "string array");
        check(v && v->items.size() == 2 && v->items[0].s == "alpha" && v->items[1].s == "beta", "string array items");
    }
    check(src->meta("no.such.key") == nullptr, "meta() misses an unknown key");
    check(md.size() == kv.size(), "metadata() holds every written key");

    // the single shard: whole mapping, data start, and consistency with the per-tensor map()
    check(src->shard_count() == 1, "one shard");
    check(src->shard_path(0) == (dir / "meta.gguf").string(), "shard_path(0) is the file");
    ShardMapping sm;
    check(src->map_shard(0, sm), "map_shard(0) succeeds");
    check(sm.base != nullptr, "shard base is mapped");
    check(sm.bytes == w.size && sm.file_bytes == w.size, "shard bytes / file_bytes are the file size");
    check(sm.data_start == w.data_start, "shard data_start is the header's end");
    const std::vector<TensorRef> refs = src->tensors();
    check(!refs.empty(), "the fixture has a tensor");
    if (!refs.empty()) {
        MappedView mv;
        check(src->map(refs[0], mv), "per-tensor map succeeds");
        check(sm.data_start + refs[0].offset == mv.file_offset, "data_start + offset == map().file_offset");
    }
    // out-of-range shard index refuses and sets error()
    check(src->shard_path(1).empty(), "shard_path(1) is empty");
    check(!src->error().empty(), "a bad shard_path sets error()");
    ShardMapping bad;
    check(!src->map_shard(1, bad), "map_shard(1) refuses");
    check(!src->error().empty(), "a bad map_shard sets error()");

    // a split model: two shards, metadata from shard 0, each shard mappable
    const Tensor a0{"blk.0.a", {64}, 0, 10}, a1{"blk.0.b", {32}, 1, 11};
    const Tensor a2{"blk.1.a", {64}, 0, 12}, a3{"blk.1.b", {32}, 1, 13};
    const std::vector<Kv> head = {kv_str("general.architecture", "test"), kv_u16("split.no", 0),
                                  kv_u16("split.count", 2), kv_i32("split.tensors.count", 4)};
    const std::vector<Kv> tail = {kv_u16("split.no", 1), kv_u16("split.count", 2),
                                  kv_i32("split.tensors.count", 4)};
    const Written w0 = write_gguf(dir / "split-m-00001-of-00002.gguf", head, {a0, a1});
    write_gguf(dir / "split-m-00002-of-00002.gguf", tail, {a2, a3});
    auto sp = GgufSource::create(dir / "split-m-00001-of-00002.gguf", err);
    check(sp != nullptr, "split create succeeds");
    if (!sp) return;
    check(sp->shard_count() == 2, "two shards");
    check(sp->shard_path(0) == (dir / "split-m-00001-of-00002.gguf").string(), "shard 0 path");
    check(sp->shard_path(1) == (dir / "split-m-00002-of-00002.gguf").string(), "shard 1 path");
    const MetaValue* arch = sp->meta("general.architecture");
    check(arch != nullptr && arch->s == "test", "metadata comes from shard 0");
    const MetaValue* sno = sp->meta("split.no");
    check(sno != nullptr && sno->as_u64() == 0, "split.no is shard 0's (0)");
    ShardMapping s0, s1;
    check(sp->map_shard(0, s0), "map_shard(0) of the split");
    check(sp->map_shard(1, s1), "map_shard(1) of the split");
    check(s0.base != nullptr && s1.base != nullptr, "both shards map");
    check(s0.file_bytes == w0.size, "shard 0 file_bytes");
    check(s0.data_start + sp->tensors()[0].offset == [&] {
              MappedView mv;
              sp->map(sp->tensors()[0], mv);
              return mv.file_offset;
          }(),
          "split shard-0 data_start + offset == map().file_offset");
}

// ---- the open() factory's sniff

void test_open_sniff(const fs::path& dir) {
    std::fprintf(stderr, "open() sniff:\n");
    const std::vector<Tensor> ts = {{"blk.0.w", {64}, 0, 1}};
    write_gguf(dir / "sniff.gguf", {kv_str("general.architecture", "test")}, ts);

    std::string err;
    auto src = open(dir / "sniff.gguf", err);
    check(src != nullptr, "open() reads a GGUF");
    check(src && std::strcmp(src->kind(), "gguf") == 0, "open() gives a GgufSource");

    // a non-GGUF file refuses with the magic named
    {
        std::ofstream f(dir / "notgguf.bin", std::ios::binary);
        f.write("RIFFxxxx", 8);
    }
    err.clear();
    check(open(dir / "notgguf.bin", err) == nullptr, "open() refuses a non-GGUF");
    check(err.find("not a GGUF") != std::string::npos, "the refusal names the bad magic");

    // a missing path refuses
    err.clear();
    check(open(dir / "missing.gguf", err) == nullptr, "open() refuses a missing path");
    check(!err.empty(), "the missing-path refusal has a message");

    // a directory is a QFN pack folder only with an index.txt; this one has none, so it is not an artifact
    err.clear();
    check(open(dir, err) == nullptr, "open() refuses a directory with no index.txt");
    check(err.find("not a QFN pack folder") != std::string::npos, "the directory refusal says why");
}

// ---- files_identity

void test_files_identity(const fs::path& dir) {
    std::fprintf(stderr, "files_identity:\n");
    {
        std::ofstream f(dir / "a.bin", std::ios::binary);
        const std::vector<uint8_t> b(4096);
        f.write((const char*) b.data(), (std::streamsize) b.size());
    }
    {
        std::ofstream f(dir / "b.bin", std::ios::binary);
        const std::vector<uint8_t> b(4096, 0xAB);
        f.write((const char*) b.data(), (std::streamsize) b.size());
    }
    std::string err;
    uint64_t id_a = 0, id_a2 = 0, id_b = 0, id_none = 0;
    check(files_identity({(dir / "a.bin").string()}, id_a, err), "identity of one file");
    check(files_identity({(dir / "a.bin").string()}, id_a2, err), "identity again");
    check(id_a == id_a2 && id_a != 0, "identity is stable");
    check(files_identity({(dir / "b.bin").string()}, id_b, err), "identity of another file");
    check(id_a != id_b, "different bytes give a different identity");
    // content, not location: the same bytes under another path keep the identity
    fs::copy_file(dir / "a.bin", dir / "a_copy.bin");
    uint64_t id_copy = 0;
    check(files_identity({(dir / "a_copy.bin").string()}, id_copy, err), "identity of the copy");
    check(id_copy == id_a, "the copy keeps the identity (content, not location)");
    // a missing file is an error, not a zero
    check(!files_identity({(dir / "gone.bin").string()}, id_none, err), "a missing file refuses");
    check(!err.empty(), "the missing-file refusal has a message");
    // order matters
    uint64_t id_ab = 0, id_ba = 0;
    check(files_identity({(dir / "a.bin").string(), (dir / "b.bin").string()}, id_ab, err), "identity of a,b");
    check(files_identity({(dir / "b.bin").string(), (dir / "a.bin").string()}, id_ba, err), "identity of b,a");
    check(id_ab != id_ba, "the file order is part of the identity");
}

}  // namespace

int main() {
    try {
        TempDir dir;
        test_single_shard(dir.path);
        test_split(dir.path);
        test_metadata_and_shards(dir.path);
        test_open_sniff(dir.path);
        test_files_identity(dir.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "artifact source_test threw: %s\n", e.what());
        return 1;
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "artifact source_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("artifact source_test: %d checks OK\n", g_checks);
    return 0;
}