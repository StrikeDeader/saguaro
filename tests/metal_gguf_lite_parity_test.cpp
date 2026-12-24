// tests/metal_gguf_lite_parity_test.cpp - PLAN-p8 item 5, the QM half: the Metal tree's own GGUF reader
// (gguf_lite) against the shared artifact reader (GgufSource), field for field, on one small synthetic GGUF.
//
// The plan's parity proof for QM: "the parsing must give the same tensors, offsets, types and metadata".
// gguf_lite is plain C++ and compiles here on Linux beside the REAL ref:: block geometry it uses for tensor
// byte counts (engines/qfn/metal/src/ref_quant.cpp), so this test compares the old parser against the new
// reader with no stub geometry in between: if strata's block_geometry disagreed with ref:: for a type, the
// bytes field (and the payload bound) would differ and the check below would fail.
//
// What is compared, for every tensor and every metadata key gguf_lite exposes:
//   * the tensor SET is the same (same names, same count - neither side lists a tensor the other misses);
//   * per tensor: name, shape (ggml order), type id, byte count, and the FILE-RELATIVE offset - gguf_lite's
//     Tensor.offset is data_start + raw, GgufSource's TensorRef.offset is raw, so the check is
//     gguf.offset == shard.data_start + ref.offset; and the payload bytes each reader lands on are equal;
//   * meta_str / meta_num: every string and scalar gguf_lite keeps, GgufSource's metadata() carries with the
//     same value (MetaValue::num() is sign-aware, matching gguf_lite's scalar_num);
//   * file_bytes and the single-shard mapping.
// The one deliberate difference is documented, not hidden: gguf_lite DROPS array metadata (it is neither a
// string nor a scalar), while GgufSource keeps it.  The fixture carries one array; the test asserts gguf_lite
// drops it and GgufSource parses it - the engines read no array metadata from this file, so the superset is
// harmless, and the plan's "same metadata" is about the fields gguf_lite actually exposed.
#include "gguf_lite.h"

#include "ref_quant.h"

#include "engine/model_file.hpp"

#include "saguaro/artifact/gguf_source.hpp"

#include <unistd.h>   // getpagesize: the page-rounded map_bytes check

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using saguaro::artifact::GgufSource;
using saguaro::artifact::MetaValue;
using saguaro::artifact::ShardMapping;
using saguaro::artifact::TensorRef;
using strata::metal_engine::ModelFile;
using strata::metal_engine::ModelTensor;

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
        // The house temp root is $TMPDIR (the suite runs with TMPDIR=scratch, so the fixture stays inside the
        // worktree); resolved against the cwd when relative, never the system /tmp.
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
        path = root / ("gguf-lite-parity-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- the synthetic GGUF v3 writer (the runtime/artifact source_test.cpp pattern, self-contained).
// Tensor payloads are sized with the REAL ref:: block geometry (the same functions gguf_lite uses), so the
// data section is exactly what both readers expect for the fixture's types.

struct FKV {
    std::string key;
    uint32_t type = 8;          // GGUF value type number
    std::string s;              // string payload
    double num = 0;             // scalar payload
    uint32_t elem = 0;          // array element type
    std::vector<FKV> items;     // array elements
};

struct FTensor {
    std::string name;
    std::vector<uint64_t> shape;   // ggml order: shape[0] is the contiguous dimension
    int type = 0;
    uint8_t seed = 1;
};

inline uint64_t fpayload_bytes(const FTensor& t) {
    uint64_t n = 1;
    for (uint64_t d : t.shape) n *= d;
    return ref::row_bytes(t.type, (int) n);   // n / block_elems * block_bytes
}

inline uint8_t pattern(uint8_t seed, uint64_t i) {
    return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu);
}

// one value's payload (no type number); arrays recurse into their elements (which carry no type of their own)
inline void append_payload(std::vector<uint8_t>& b, const FKV& k) {
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    switch (k.type) {
        case 0: { uint8_t v = (uint8_t) k.num; put(&v, 1); break; }
        case 1: { int8_t v = (int8_t) (int64_t) k.num; put(&v, 1); break; }
        case 2: { uint16_t v = (uint16_t) k.num; put(&v, 2); break; }
        case 3: { int16_t v = (int16_t) (int64_t) k.num; put(&v, 2); break; }
        case 4: { uint32_t v = (uint32_t) k.num; put(&v, 4); break; }
        case 5: { int32_t v = (int32_t) (int64_t) k.num; put(&v, 4); break; }
        case 6: { float v = (float) k.num; put(&v, 4); break; }
        case 7: { uint8_t v = k.num != 0 ? 1 : 0; put(&v, 1); break; }
        case 8: puts(k.s); break;
        case 10: put64((uint64_t) k.num); break;
        case 11: put64((uint64_t) (int64_t) k.num); break;
        case 12: put(&k.num, 8); break;
        case 9: {
            put32(k.elem);
            put64(k.items.size());
            for (const FKV& it : k.items) append_payload(b, it);
            break;
        }
        default: throw std::runtime_error("parity fixture: unsupported metadata type");
    }
}

inline void append_value(std::vector<uint8_t>& b, const FKV& k) {
    uint32_t t = k.type;
    b.insert(b.end(), (const uint8_t*) &t, (const uint8_t*) &t + sizeof(t));
    append_payload(b, k);
}

struct Written {
    uint64_t data_start = 0;
    uint64_t size = 0;
    std::vector<uint64_t> offsets;   // per tensor, from data_start
};

inline Written write_gguf(const fs::path& path, const std::vector<FKV>& kv, const std::vector<FTensor>& ts) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(0x46554747u);   // magic
    put32(3);             // version
    put64(ts.size());
    put64(kv.size());
    for (const FKV& k : kv) {
        puts(k.key);
        append_value(b, k);
    }
    Written w;
    std::vector<uint64_t> bytes;
    uint64_t at = 0;
    for (const FTensor& t : ts) {
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32((uint32_t) t.type);
        put64(at);
        w.offsets.push_back(at);
        bytes.push_back(fpayload_bytes(t));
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
    if (!f) throw std::runtime_error("parity fixture: cannot write " + path.string());
    return w;
}

// The bytes the fixture wrote for tensor i, for the read-back comparison.
std::vector<uint8_t> expected_bytes(const FTensor& t) {
    const uint64_t n = fpayload_bytes(t);
    std::vector<uint8_t> out((size_t) n);
    for (uint64_t j = 0; j < n; ++j) out[(size_t) j] = pattern(t.seed, j);
    return out;
}

bool num_eq(double a, double b) { return std::fabs(a - b) < 1e-9; }

}  // namespace

int main() {
    try {
        TempDir dir;
        std::fprintf(stderr, "gguf_lite vs GgufSource parity:\n");

        // A single-file fixture (gguf_lite is single-file): six tensors over the geometry the two readers
        // must agree on (scalar F32/F16/BF16, a 32-element block type, two 256-element K-quants), and the
        // metadata gguf_lite exposes (two strings, five scalars of differing widths/signs) plus one array it
        // drops.  Shapes keep shape[0] a multiple of the block element count, as strata's payload bound needs.
        const std::vector<FTensor> ts = {
            {"blk.0.attn_q.weight", {64, 8}, ref::F32, 1},     // 1 elem / 4 B
            {"blk.0.attn_k.weight", {32}, ref::F16, 2},        // 1 elem / 2 B
            {"blk.0.attn_v.weight", {16}, ref::BF16, 3},       // 1 elem / 2 B
            {"blk.0.ffn_gate.weight", {64, 8}, ref::Q8_0, 4},  // 32 elems / 34 B
            {"blk.0.ffn_up.weight", {256, 4}, ref::Q4_K, 5},   // 256 elems / 144 B
            {"blk.0.ffn_down.weight", {256, 2}, ref::Q6_K, 6}, // 256 elems / 210 B
        };
        const std::vector<FKV> kv = {
            FKV{"general.architecture", 8, "test", 0, 0, {}},
            FKV{"tokenizer.ggml.model", 8, "llama", 0, 0, {}},
            FKV{"qwen4exp.rope.freq_base", 6, "", 10000.0, 0, {}},   // f32
            FKV{"test.negative_i32", 5, "", -42.0, 0, {}},           // i32, sign-aware
            FKV{"test.big_u64", 10, "", 12345678901.0, 0, {}},       // u64 (< 2^53, exact as a double)
            FKV{"test.pi_f64", 12, "", 2.718281828459045, 0, {}},    // f64
            FKV{"test.flag", 7, "", 1.0, 0, {}},                     // bool
            FKV{"test.arr", 9, "", 0, 5, {FKV{"", 5, "", 1, 0, {}}, FKV{"", 5, "", -2, 0, {}},
                                            FKV{"", 5, "", 3, 0, {}}}},   // i32 array (gguf_lite drops it)
        };
        const Written w = write_gguf(dir.path / "parity.gguf", kv, ts);

        // ---- the old parser
        gguf::File old;
        std::string old_err;
        check(old.open((dir.path / "parity.gguf").string(), old_err), "gguf_lite opens the fixture");
        if (g_fail != 0) return 1;

        // ---- the new reader
        std::string new_err;
        auto src = GgufSource::create(dir.path / "parity.gguf", new_err);
        check(src != nullptr, std::string("GgufSource opens the fixture: ") + new_err);
        if (!src) return 1;

        ShardMapping sm;
        check(src->map_shard(0, sm), "GgufSource maps shard 0");
        check(src->shard_count() == 1, "the fixture is a single shard");

        // ---- the tensor set is the same, and every field agrees
        const std::vector<TensorRef> refs = src->tensors();
        check(refs.size() == old.tensors.size(), "both readers list the same tensor count");
        check(refs.size() == ts.size(), "the count is the fixture's");

        for (const FTensor& t : ts) {
            const gguf::Tensor* o = old.find(t.name);
            check(o != nullptr, "gguf_lite lists " + t.name);
            const TensorRef* r = src->find(t.name);
            check(r != nullptr, "GgufSource lists " + t.name);
            if (!o || !r) continue;

            check((int) r->type == t.type, t.name + ": type id agrees");
            check(o->shape == r->shape, t.name + ": shape agrees (ggml order)");
            check(o->bytes == r->bytes, t.name + ": byte count agrees (ref:: vs strata geometry)");
            check(o->bytes == fpayload_bytes(t), t.name + ": byte count is the fixture's");
            // gguf_lite's offset is file-relative; GgufSource's is data-relative, so + data_start
            check(o->offset == sm.data_start + r->offset, t.name + ": file offset agrees");
            check(o->offset == w.data_start + w.offsets[&t - ts.data()], t.name + ": offset is the fixture's");

            // the payload bytes each reader lands on are the same
            const std::vector<uint8_t> want = expected_bytes(t);
            std::vector<uint8_t> got_old(want.size()), got_new(want.size());
            std::memcpy(got_old.data(), (const uint8_t*) old.map + o->offset, (size_t) want.size());
            check(src->read(*r, 0, got_new.data(), got_new.size()), t.name + ": GgufSource reads the payload");
            check(got_old == got_new, t.name + ": both readers land on the same bytes");
            check(got_new == want, t.name + ": the bytes are the fixture's pattern");
        }

        // ---- metadata: every string and scalar gguf_lite keeps, GgufSource carries with the same value
        for (const auto& [key, val] : old.meta_str) {
            const MetaValue* m = src->meta(key);
            check(m != nullptr && m->kind == MetaValue::STRING, "meta_str key " + key + " is a string");
            check(m && m->s == val, "meta_str " + key + " value agrees");
        }
        for (const auto& [key, val] : old.meta_num) {
            const MetaValue* m = src->meta(key);
            check(m != nullptr && m->is_num(), "meta_num key " + key + " is numeric");
            check(m && num_eq(m->num(), val), "meta_num " + key + " value agrees (sign-aware)");
        }
        // the specific values the fixture wrote, pinned (sign-aware num() against gguf_lite's scalar_num)
        check(num_eq(src->meta("qwen4exp.rope.freq_base")->num(), 10000.0), "rope.freq_base == 10000.0");
        check(num_eq(src->meta("test.negative_i32")->num(), -42.0), "negative i32 is sign-aware (-42)");
        check(src->meta("test.big_u64")->as_u64() == 12345678901ULL, "u64 payload exact");
        check(num_eq(src->meta("test.pi_f64")->num(), 2.718281828459045), "f64 payload agrees");
        check(num_eq(src->meta("test.flag")->num(), 1.0), "bool is 1");

        // ---- the documented difference: gguf_lite drops array metadata, GgufSource keeps it
        check(old.meta_str.find("test.arr") == old.meta_str.end() &&
                  old.meta_num.find("test.arr") == old.meta_num.end(),
              "gguf_lite drops the array (neither meta_str nor meta_num)");
        const MetaValue* arr = src->meta("test.arr");
        check(arr != nullptr && arr->is_array() && arr->count == 3, "GgufSource keeps the array (count 3)");
        check(arr && arr->items.size() == 3 && arr->items[0].num() == 1.0 && arr->items[1].num() == -2.0 &&
                  arr->items[2].num() == 3.0,
              "GgufSource's array items, sign-aware inside");

        // ---- file size and the mapping
        check(old.file_bytes == w.size, "gguf_lite file_bytes is the file size");
        check(sm.file_bytes == w.size && sm.bytes == w.size, "GgufSource shard file_bytes / bytes are the file size");
        check(sm.data_start == w.data_start, "GgufSource data_start is the header's end");
        check(old.map != nullptr, "gguf_lite mapped the file");

        // ---- the engine's container (ModelFile, fed by GgufSource) gives the old parser's view: this is the
        // load boundary the Metal engine moves onto, so it is pinned here against the frozen gguf_lite too
        {
            ModelFile mf;
            std::string mf_err;
            check(mf.open((dir.path / "parity.gguf").string(), mf_err), "ModelFile opens the fixture");
            check(mf.path == (dir.path / "parity.gguf").string(), "ModelFile path");
            check(mf.tensors.size() == old.tensors.size(), "ModelFile lists the same tensor count");
            for (const auto& [name, ot] : old.tensors) {
                const auto it = mf.tensors.find(name);
                check(it != mf.tensors.end(), "ModelFile lists " + name);
                if (it == mf.tensors.end()) continue;
                const ModelTensor& mt = it->second;
                check(mt.shape == ot.shape, "ModelFile " + name + ": shape");
                check(mt.type == ot.type, "ModelFile " + name + ": type");
                check(mt.bytes == ot.bytes, "ModelFile " + name + ": bytes");
                check(mt.offset == ot.offset, "ModelFile " + name + ": file-relative offset");
                const ModelTensor* f = mf.find(name);
                check(f != nullptr && f == &it->second, "ModelFile find(" + name + ")");
            }
            check(mf.meta_str == old.meta_str, "ModelFile meta_str == gguf_lite's");
            check(mf.meta_num == old.meta_num, "ModelFile meta_num == gguf_lite's");
            check(mf.file_bytes == w.size, "ModelFile file_bytes");
            const size_t page = (size_t) getpagesize();
            check(mf.map_bytes == (w.size + page - 1) / page * page, "ModelFile map_bytes is page-rounded");
            check(mf.map != nullptr, "ModelFile mapped the file");
            // the payload the engine would read through the mapping, at the tensor's file offset
            for (const FTensor& t : ts) {
                const ModelTensor* mt = mf.find(t.name);
                if (mt == nullptr) continue;
                const std::vector<uint8_t> want = expected_bytes(t);
                std::vector<uint8_t> got(want.size());
                std::memcpy(got.data(), (const uint8_t*) mf.map + mt->offset, (size_t) want.size());
                check(got == want, "ModelFile maps " + t.name + " at the right file offset");
            }
        }

        if (g_fail != 0) {
            std::fprintf(stderr, "metal gguf_lite parity: %d of %d checks FAILED\n", g_fail, g_checks);
            return 1;
        }
        std::printf("metal gguf_lite parity: %d checks OK\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "metal gguf_lite parity threw: %s\n", e.what());
        return 1;
    }
}