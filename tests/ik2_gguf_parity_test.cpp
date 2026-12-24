// tests/ik2_gguf_parity_test.cpp - PLAN-p8 item 5, the IK2 half: the Metal engine's GGUF reader (gguf_ik2.hpp)
// against the shared artifact reader (GgufSource), field for field, on one small synthetic GGUF.
//
// The plan's parity proof for IK2: "the parsing must give the same tensors, offsets, types and metadata".
// gguf_ik2.hpp is header-only plain C++ and builds on Linux, so this test opens one fixture through the old
// parser (ik2::gguf::File) and the new reader (saguaro::artifact::GgufSource) and compares every field. The
// fixture spans all eight tensor types gguf_ik2 decodes (F32 / F16 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / NVFP4)
// - strata's block_geometry agrees with gguf_ik2's block_geom on each, so the bytes check is a real test of
// that agreement, not a tautology - and every metadata kind gguf_ik2 reads (its rd_val handles value types
// 0..9: the small ints, u32, f32, bool, string, and arrays of both).
//
// What is compared, per tensor and per metadata key:
//   * the tensor SET is the same (names, count);
//   * per tensor: name, shape (ne == shape, ggml order), type id, byte count, and the DATA-RELATIVE offset
//     (gguf_ik2's Tensor.off and GgufSource's TensorRef.offset are both from the data section's start, so
//     they compare directly - unlike QM's gguf_lite, whose offset was file-relative), plus the payload bytes
//     each reader lands on and gguf_ik2's mapped_offset == GgufSource's map().file_offset;
//   * meta: every key gguf_ik2 keeps, GgufSource's metadata() carries with the same value - strings equal,
//     scalars equal through gguf_ik2's Value::num and MetaValue::num() (both sign-aware for the signed
//     kinds), arrays equal item for item (the fixture's arrays are within both readers' limits);
//   * the file size and the data section's start.
// The one capability difference is documented, not hidden: gguf_ik2's rd_val stops at value type 9, so it
// cannot read a u64 / i64 / f64 metadata value, while GgufSource reads all of GGUF's types 0..12. The IK2
// engine's config reads no such key, so the superset is harmless; the fixture stays within 0..9 (what both
// read) and the REPORT lists the superset. gguf_ik2 also caps an array at 2^20 items and keeps them all,
// while GgufSource keeps an exact count and a 64-item sample - the fixture's arrays are within both.
#include "ref/gguf_ik2.hpp"

#include "saguaro/artifact/gguf_source.hpp"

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
        path = root / ("gguf-ik2-parity-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- the synthetic GGUF v3 writer (the QM parity test's pattern, self-contained).  Tensor payloads are sized
// with gguf_ik2's OWN block geometry (the geometry it reads byte counts with, which strata agrees on), so the
// data section is exactly what both readers expect for the fixture's types.

struct FKV {
    std::string key;
    uint32_t type = 8;          // GGUF value type number (gguf_ik2 reads 0..9)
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
    int nval = 0, nbytes = 0;
    if (!ik2::gguf::block_geom(t.type, nval, nbytes)) throw std::runtime_error("parity: undecodable type " + t.name);
    return n / (uint64_t) nval * (uint64_t) nbytes;
}

inline uint8_t pattern(uint8_t seed, uint64_t i) {
    return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu);
}

// one value's payload (no type number); array elements carry no type of their own (the array's single element
// type governs all), so they are written with this too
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
        std::fprintf(stderr, "gguf_ik2 vs GgufSource parity:\n");

        // A single-file fixture.  Shapes keep shape[0] a multiple of the block element count, which is what
        // both readers' payload bounds need (strata checks shape[0] % block_elems, gguf_ik2 the total).
        const std::vector<FTensor> ts = {
            {"token_embd.weight", {64, 8}, ik2::gguf::kF32, 1},      // 1 elem / 4 B
            {"blk.0.attn_norm.weight", {32}, ik2::gguf::kF16, 2},    // 1 elem / 2 B
            {"blk.0.ffn_norm.weight", {16}, ik2::gguf::kBF16, 3},    // 1 elem / 2 B
            {"blk.0.attn_q.weight", {64, 8}, ik2::gguf::kQ8_0, 4},   // 32 elems / 34 B
            {"blk.0.ffn_gate.weight", {256, 4}, ik2::gguf::kQ4_K, 5},   // 256 / 144 B
            {"blk.0.ffn_up.weight", {256, 2}, ik2::gguf::kQ5_K, 6},     // 256 / 176 B
            {"blk.0.ffn_down.weight", {256, 2}, ik2::gguf::kQ6_K, 7},   // 256 / 210 B
            {"blk.0.ffn_gate_up_exps.weight", {64, 4}, ik2::gguf::kNVFP4, 8},   // 64 / 36 B
        };
        const std::vector<FKV> kv = {
            FKV{"general.architecture", 8, "inkling2_loop", 0, 0, {}},
            FKV{"test.f32", 6, "", 2.5, 0, {}},
            FKV{"test.neg_i32", 5, "", -123456, 0, {}},        // sign-aware in both
            FKV{"test.u32", 4, "", 3000000000, 0, {}},
            FKV{"test.u16", 2, "", 65535, 0, {}},
            FKV{"test.neg_i8", 1, "", -100, 0, {}},            // sign-aware in both
            FKV{"test.bool", 7, "", 1, 0, {}},
            FKV{"test.arr", 9, "", 0, 5, {FKV{"", 5, "", 7, 0, {}}, FKV{"", 5, "", -8, 0, {}},
                                            FKV{"", 5, "", 9, 0, {}}}},      // i32 array
            FKV{"test.strs", 9, "", 0, 8, {FKV{"", 8, "x", 0, 0, {}}, FKV{"", 8, "yy", 0, 0, {}}}},  // string array
        };
        const Written w = write_gguf(dir.path / "parity.gguf", kv, ts);

        // ---- the old parser
        ik2::gguf::File old;
        std::string old_err;
        check(old.open((dir.path / "parity.gguf").string(), old_err), "gguf_ik2 opens the fixture");
        if (g_fail != 0) return 1;

        // ---- the new reader
        std::string new_err;
        auto src = GgufSource::create(dir.path / "parity.gguf", new_err);
        check(src != nullptr, std::string("GgufSource opens the fixture: ") + new_err);
        if (!src) return 1;
        ShardMapping sm;
        check(src->map_shard(0, sm), "GgufSource maps shard 0");
        check(src->shard_count() == 1, "the fixture is a single shard");

        // ---- the tensor set + every field
        const std::vector<TensorRef> refs = src->tensors();
        check(refs.size() == old.tensors.size(), "both readers list the same tensor count");
        check(refs.size() == ts.size(), "the count is the fixture's");
        for (const FTensor& t : ts) {
            const ik2::gguf::Tensor* o = old.info(t.name);
            check(o != nullptr, "gguf_ik2 lists " + t.name);
            const TensorRef* r = src->find(t.name);
            check(r != nullptr, "GgufSource lists " + t.name);
            if (!o || !r) continue;
            check((int) r->type == t.type, t.name + ": type id agrees");
            check(o->ne == r->shape, t.name + ": shape (ne == shape, ggml order)");
            check(o->bytes == r->bytes, t.name + ": byte count agrees (gguf_ik2 vs strata geometry)");
            check(o->bytes == fpayload_bytes(t), t.name + ": byte count is the fixture's");
            // both offsets are data-relative: they compare directly
            check(o->off == r->offset, t.name + ": data-relative offset agrees");
            check(o->off == w.offsets[&t - ts.data()], t.name + ": offset is the fixture's");
            uint64_t want_els = 1;
            for (uint64_t d : r->shape) want_els *= d;
            check(o->elements() == want_els, t.name + ": element count agrees");
            // gguf_ik2's mapped_offset == GgufSource's map().file_offset (data_start + offset)
            {
                saguaro::artifact::MappedView mv;
                check(src->map(*r, mv), t.name + ": GgufSource maps the tensor");
                check(old.mapped_offset(*o) == mv.file_offset, t.name + ": mapped_offset == map().file_offset");
                // the payload bytes each reader lands on are the same, and are the fixture's pattern
                const std::vector<uint8_t> want = expected_bytes(t);
                std::vector<uint8_t> got_old(want.size()), got_new(want.size());
                std::memcpy(got_old.data(), old.data_of(*o), (size_t) want.size());
                check(src->read(*r, 0, got_new.data(), got_new.size()), t.name + ": GgufSource reads the payload");
                check(got_old == got_new, t.name + ": both readers land on the same bytes");
                check(got_new == want, t.name + ": the bytes are the fixture's pattern");
            }
        }

        // ---- metadata: every key gguf_ik2 keeps, GgufSource carries with the same value
        for (const auto& [key, ov] : old.meta) {
            const MetaValue* m = src->meta(key);
            check(m != nullptr, "GgufSource has metadata key " + key);
            if (!m) continue;
            if (ov.is_array()) {
                check(m->is_array(), key + ": is an array in both");
                check(m->count == ov.items.size(), key + ": array count agrees");
                bool items_ok = m->items.size() == ov.items.size();
                for (size_t i = 0; items_ok && i < ov.items.size(); ++i) {
                    if (ov.items[i].type == 8) items_ok = items_ok && m->items[i].s == ov.items[i].str;
                    else items_ok = items_ok && num_eq(m->items[i].num(), ov.items[i].num);
                }
                check(items_ok, key + ": array items agree");
            } else if (ov.type == 8) {
                check(m->kind == MetaValue::STRING && m->s == ov.str, key + ": string agrees");
            } else {
                check(m->is_num() && num_eq(m->num(), ov.num), key + ": scalar agrees (sign-aware)");
            }
        }
        check(old.meta.size() == kv.size(), "gguf_ik2 kept every written key");
        check(src->metadata().size() == kv.size(), "GgufSource kept every written key");
        // the sign-aware scalars pinned (gguf_ik2's Value::num and MetaValue::num() both sign-extend)
        check(num_eq(src->meta("test.neg_i32")->num(), -123456.0), "negative i32 is sign-aware");
        check(num_eq(src->meta("test.neg_i8")->num(), -100.0), "negative i8 is sign-aware");
        check(src->meta("test.u32")->as_u64() == 3000000000ULL, "u32 payload exact");
        check(num_eq(src->meta("test.f32")->num(), 2.5), "f32 payload agrees");

        // ---- file size and the data section's start
        check(old.mapped_bytes() == w.size, "gguf_ik2 mapped_bytes is the file size");
        check(sm.file_bytes == w.size && sm.bytes == w.size, "GgufSource shard file_bytes / bytes are the file size");
        // gguf_ik2's data section start, derived from a tensor: mapped_offset - off
        {
            const ik2::gguf::Tensor* o = old.info(ts[0].name);
            if (o) {
                const uint64_t data_off = (const uint8_t*) old.data_of(*o) - (const uint8_t*) old.mapped() - o->off;
                check(data_off == w.data_start, "gguf_ik2 data_start is the header's end");
                check(data_off == sm.data_start, "gguf_ik2 data_start == GgufSource data_start");
            }
        }

        if (g_fail != 0) {
            std::fprintf(stderr, "ik2 gguf parity: %d of %d checks FAILED\n", g_fail, g_checks);
            return 1;
        }
        std::printf("ik2 gguf parity: %d checks OK\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ik2 gguf parity threw: %s\n", e.what());
        return 1;
    }
}