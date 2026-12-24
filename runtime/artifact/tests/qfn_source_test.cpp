// runtime/artifact/tests/qfn_source_test.cpp - the QfnSource CPU unit test AND the parity proof
// (PLAN-migration P8 item 3; ref/ARCH-saguaro.md section 11).
//
// No GPU, no CUDA toolkit, no engine binary, no model files: the fixture pack is tiny and written here, and
// the engine's own reader runs against the gpu::fake shim (the pattern tests/gpu_fake_test.cpp and the two
// gpu_fake_expert_cache tests established - src/gpu/fake/compat first on the include path, every CUDA name
// landing on host memory).  The parity half is the point of the whole adapter: it loads the SAME fixture
// pack with the engine's strata::core::WeightTable::load AND with QfnSource, and proves the two list the
// same tensors and read the same bytes - so QfnSource reads the QFN pack folder the way the engine reads it
// today, not the way this test assumes.
//
// The fixture holds four rows the engine's loader copies unchanged (0 verbatim, 2 f32, 4 raw bf16), where the
// arena it fills holds the pack's own bytes and the byte comparison is exact, plus one row it CONVERTS (1, bf16
// promoted to f32 in the pack), where the two readers differ by design: QfnSource hands back the pack's raw
// bytes and the arena holds the engine's high-16-bits narrowing - and the test checks both halves against the
// same source pattern.  Kinds 1/3 are the common case in real packs (weights.hpp: the pack holds bf16 promoted
// to f32), so a parity fixture that never converted anything would not cover the shape packs actually use.
#include "saguaro/artifact/source.hpp"
#include "saguaro/artifact/qfn_source.hpp"

#include "saguaro_qfn/core/weights.hpp"   // the engine's current reader: strata::core::WeightTable

#include <cuda_runtime.h>            // the gpu::fake shim (src/gpu/fake/compat, first on the include path)
#include "gpu_fake.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
        // worktree); resolved against the cwd when relative, created if missing, never the system /tmp.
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
        path = root / ("artifact-qfn-test-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- the fixture pack -----------------------------------------------------------------------------
//
// Five dense tensors over two pack files.  The layout (src per file, dst in one arena at align 64) is computed
// here, not hardcoded, so the index.txt the engine parses and the files it reads cannot drift.  One row (kind 1)
// is a kind the engine CONVERTS; the rest are copied unchanged.

struct FTensor {
    const char* name;
    int file;      // 0 dense.bin, 1 embd.bin
    int kind;      // 0 verbatim, 1 bf16_in_f32 (converted), 2 f32, 4 raw bf16
    uint64_t ne0, ne1;
};

const FTensor kTensors[] = {
    {"blk.0.attn_q.weight", 0, 2, 4, 2},    // f32,        8 elems, 32 B in / 32 B out
    {"blk.0.ffn_gate.weight", 0, 0, 4, 2},  // verbatim,   8 elems, 16 B in / 16 B out
    {"blk.0.ffn_down.weight", 0, 4, 4, 2},  // raw bf16,   8 elems, 16 B in / 16 B out
    {"blk.0.attn_k.weight", 0, 1, 4, 2},    // bf16 in f32, 8 elems, 32 B in / 16 B out - the engine CONVERTS
    {"token_embd.weight", 1, 2, 4, 1},      // f32,        4 elems, 16 B in / 16 B out
};
constexpr int kNumTensors = 5;
constexpr int kAlign = 64;

// Source and destination width per element.  Kinds 1/3 (bf16/f16 promoted to f32 in the pack) are the only
// rows the engine's loader CONVERTS: 4 B/elem in, the high 16 bits (2 B/elem) out.  Every other kind is a
// straight copy, source width == destination width.
uint64_t src_elem_bytes(int kind) { return (kind == 1 || kind == 3 || kind == 2) ? 4 : 2; }
uint64_t dst_elem_bytes(int kind) { return (kind == 1 || kind == 3) ? 2 : src_elem_bytes(kind); }
bool converts(int kind) { return kind == 1 || kind == 3; }
uint64_t tensor_src_bytes(const FTensor& t) { return t.ne0 * t.ne1 * src_elem_bytes(t.kind); }
uint64_t tensor_dst_bytes(const FTensor& t) { return t.ne0 * t.ne1 * dst_elem_bytes(t.kind); }

// The pattern every fixture byte follows, indexed by the ABSOLUTE offset in its file and a per-file seed:
// dense.bin seed 1, embd.bin seed 2.  Both readers must hand back exactly these bytes.
uint8_t pattern(uint8_t seed, uint64_t i) { return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu); }
uint8_t file_seed(int file) { return file == 0 ? 1 : 2; }

struct Layout {
    std::array<uint64_t, kNumTensors> src_off{};
    std::array<uint64_t, kNumTensors> src_bytes{};
    std::array<uint64_t, kNumTensors> dst_off{};
    std::array<uint64_t, kNumTensors> dst_bytes{};
    std::array<uint64_t, 2> file_size{0, 0};
    uint64_t pool = 0;
};

Layout compute_layout() {
    Layout L;
    uint64_t src_at[2] = {0, 0};
    uint64_t dst = 0;
    for (int i = 0; i < kNumTensors; ++i) {
        const FTensor& t = kTensors[i];
        const uint64_t ns = tensor_src_bytes(t);
        const uint64_t nd = tensor_dst_bytes(t);
        L.src_off[i] = src_at[t.file];
        L.src_bytes[i] = ns;
        L.dst_off[i] = dst;
        L.dst_bytes[i] = nd;
        src_at[t.file] += ns;
        dst = (dst + nd + (uint64_t) kAlign - 1) / (uint64_t) kAlign * (uint64_t) kAlign;
    }
    L.file_size[0] = src_at[0];
    L.file_size[1] = src_at[1];
    L.pool = dst;
    return L;
}

// The engine's file-id-to-name mapping (weights.cpp's file_name()), mirrored here so the parity check can
// name the file the engine read each tensor from.
const char* expected_file(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";
        default: return "?";
    }
}

void write_pack(const fs::path& dir) {
    const Layout L = compute_layout();
    for (int file = 0; file < 2; ++file) {
        const std::string name = file == 0 ? "dense.bin" : "embd.bin";
        std::vector<uint8_t> buf((size_t) L.file_size[file]);
        for (uint64_t j = 0; j < L.file_size[file]; ++j) buf[(size_t) j] = pattern(file_seed(file), j);
        std::ofstream f(dir / name, std::ios::binary);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
    }
    std::ofstream idx(dir / "index.txt");
    idx << "# strata pack index v3  --  qfn_source_test fixture; do not hand-edit\n";
    idx << "# align " << kAlign << " pool " << L.pool << " tensors " << kNumTensors << "\n";
    idx << "# name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group_elems "
           "codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind\n";
    for (int i = 0; i < kNumTensors; ++i) {
        const FTensor& t = kTensors[i];
        idx << t.name << ' ' << t.file << ' ' << t.kind << ' ' << L.src_off[i] << ' ' << L.src_bytes[i] << ' '
            << L.dst_off[i] << ' ' << L.dst_bytes[i] << ' ' << t.ne0 << ' ' << t.ne1 << ' '
            // the ten conversion fields: zero for every row here - none is quantized (kind 1 is a promoted
            // float, converted by width, not a quantized plane), so codes_bytes and the rest stay 0
            << " 0 0 0 0 0 0 0 0 0 0\n";
    }
}

// The bytes tensor i's payload must hold: its slice of its file's pattern.  This is what QfnSource hands
// back for EVERY tensor - the pack's own bytes, converted or not.
std::vector<uint8_t> expected_bytes(const Layout& L, int i) {
    const FTensor& t = kTensors[i];
    std::vector<uint8_t> out((size_t) L.src_bytes[i]);
    for (uint64_t j = 0; j < L.src_bytes[i]; ++j)
        out[(size_t) j] = pattern(file_seed(t.file), L.src_off[i] + j);
    return out;
}

// What the engine's arena must hold for a CONVERTED (kind 1/3) row: the HIGH 16 BITS of each source 4-byte
// group - the engine's Bf16High transform, checked value by value against the pack's own bytes (weights.hpp's
// src_off comment: "the widening of an fp16 scale plane can be verified value by value against <file>.bin").
// Little-endian, so arena[2i] = src[4i+2] and arena[2i+1] = src[4i+3].
std::vector<uint8_t> expected_converted_bytes(const Layout& L, int i) {
    const FTensor& t = kTensors[i];
    const uint64_t elems = t.ne0 * t.ne1;
    std::vector<uint8_t> out((size_t) (elems * 2));
    for (uint64_t j = 0; j < elems; ++j) {
        out[(size_t) (2 * j)] = pattern(file_seed(t.file), L.src_off[i] + 4 * j + 2);
        out[(size_t) (2 * j + 1)] = pattern(file_seed(t.file), L.src_off[i] + 4 * j + 3);
    }
    return out;
}

// ---- the parity proof: the engine's WeightTable vs QfnSource on the same pack -----------------------

void test_parity(const fs::path& dir) {
    std::fprintf(stderr, "parity (engine WeightTable vs QfnSource):\n");
    const Layout L = compute_layout();

    // the engine's current reader, on the fake shim: size the arena, load, keep the table
    uint64_t pool = 0;
    std::string err;
    check(strata::core::WeightTable::pool_bytes(dir.string(), pool, err), "WeightTable::pool_bytes");
    check(pool == L.pool, "the engine's pool matches the fixture's");
    void* arena = nullptr;
    check(cudaMalloc(&arena, pool) == cudaSuccess, "arena allocated");
    strata::core::WeightTable wt;
    check(wt.load(dir.string(), arena, pool, err), "WeightTable::load");
    if (!err.empty() && g_fail == 0) std::fprintf(stderr, "  load said: %s\n", err.c_str());
    check(wt.all().size() == (size_t) kNumTensors, "the engine's table holds every tensor");

    // QfnSource over the same folder
    auto src = QfnSource::create(dir, err);
    check(src != nullptr, "QfnSource::create");
    if (!src) return;
    const std::vector<TensorRef> refs = src->tensors();
    check(refs.size() == (size_t) kNumTensors, "QfnSource lists every tensor");

    for (int i = 0; i < kNumTensors; ++i) {
        const FTensor& t = kTensors[i];
        const std::string label = t.name;
        const TensorRef* qr = src->find(t.name);
        check(qr != nullptr, label + ": QfnSource finds it");
        const strata::core::WeightRef* wr = wt.find(t.name);
        check(wr != nullptr, label + ": the engine finds it");
        if (qr == nullptr || wr == nullptr) continue;

        // the list agrees: source offset, source length, shape, file
        check(qr->offset == wr->src_off, label + ": offset == the engine's src_off");
        check(qr->bytes == wr->src_bytes, label + ": bytes == the engine's src_bytes");
        check(qr->offset == L.src_off[i] && qr->bytes == L.src_bytes[i], label + ": offset/bytes are the fixture's");
        check(wr->ne0 == (int64_t) t.ne0 && wr->ne1 == (int64_t) t.ne1, label + ": the engine's shape");
        check(qr->shape.size() == 2 && qr->shape[0] == t.ne0 && qr->shape[1] == t.ne1, label + ": QfnSource's shape");
        check(qr->file == expected_file(wr->file_id), label + ": QfnSource's file == the engine's file_id mapped");
        check(wr->file_id == t.file, label + ": the engine's file_id is the fixture's");
        // the type: QfnSource reports the pack's own kind; the engine folds the native 4/5 into 1/3
        const int folded = (t.kind == 4) ? 1 : (t.kind == 5) ? 3 : t.kind;
        check(qr->type == (uint32_t) t.kind, label + ": QfnSource reports the pack's kind");
        check((int) wr->kind == folded, label + ": the engine's kind is the fold of the pack's");

        // the bytes.  For a COPIED kind the arena the engine filled holds the pack's own bytes, and QfnSource's
        // read must equal them byte for byte.  For a CONVERTED kind (1/3) the two readers differ BY DESIGN - the
        // engine narrows 4 B/elem to 2, QfnSource hands back the pack's own bytes - so the test proves both
        // halves: QfnSource's read equals the RAW source pattern, and the arena equals the engine's conversion
        // of that same pattern, value by value.
        std::vector<uint8_t> got((size_t) qr->bytes);
        check(src->read(*qr, 0, got.data(), got.size()), label + ": QfnSource reads it");
        const std::vector<uint8_t> want = expected_bytes(L, i);
        check(got == want, label + ": QfnSource's bytes are the pack's own, unconverted");
        const uint8_t* in_arena = (const uint8_t*) wr->data;
        if (converts(t.kind)) {
            const std::vector<uint8_t> want_arena = expected_converted_bytes(L, i);
            check(wr->bytes == want_arena.size(), label + ": the engine's dst is the converted size");
            check(std::memcmp(in_arena, want_arena.data(), want_arena.size()) == 0,
                  label + ": the arena holds the engine's conversion of the same bytes");
        } else {
            check(wr->bytes == qr->bytes, label + ": the engine's dst_bytes == the source bytes (copied kind)");
            check(std::memcmp(got.data(), in_arena, got.size()) == 0, label + ": QfnSource's bytes == the arena's");
        }
    }

    cudaFree(arena);
}

// ---- QfnSource on its own: find, read bounds, map, identity ----------------------------------------

void test_qfn_source(const fs::path& dir) {
    std::fprintf(stderr, "QfnSource:\n");
    std::string err;
    auto src = QfnSource::create(dir, err);
    check(src != nullptr, "create");
    if (!src) return;
    check(std::strcmp(src->kind(), "qfn-pack") == 0, "kind is qfn-pack");

    check(src->find("no.such.tensor") == nullptr, "find misses an unknown name");

    // a sub-range read, and reads that refuse
    const TensorRef* a = src->find("blk.0.attn_q.weight");
    check(a != nullptr, "find the f32 tensor");
    if (a) {
        std::vector<uint8_t> sub(8);
        check(src->read(*a, 16, sub.data(), sub.size()), "sub-range read");
        bool ok = true;
        for (size_t j = 0; j < sub.size(); ++j) ok = ok && sub[j] == pattern(1, 16 + j);
        check(ok, "sub-range bytes");
        std::vector<uint8_t> tmp(8);
        check(!src->read(*a, a->bytes, tmp.data(), tmp.size()), "read at the end refuses");
        check(!src->read(*a, 0, tmp.data(), a->bytes + 1), "read past the end refuses");
        check(!src->error().empty(), "a refused read sets error()");
        check(!src->read("no.such.tensor", 0, tmp.data(), tmp.size()), "read of an unknown tensor refuses");
    }

    // map: the payload sits at base + file_offset and matches the pattern
    if (a) {
        MappedView mv;
        check(src->map(*a, mv), "map succeeds");
        check(mv.file_offset == a->offset && mv.size == a->bytes, "mapped offset/size");
        bool ok = true;
        for (uint64_t j = 0; j < mv.size; ++j) ok = ok && *mv.at(j) == pattern(1, a->offset + j);
        check(ok, "mapped bytes match the fixture's pattern");
    }

    // identity: stable, and tracks the pack's bytes
    uint64_t id1 = 0, id2 = 0;
    check(src->identity(id1, err), "identity succeeds");
    check(src->identity(id2, err), "identity again");
    check(id1 == id2 && id1 != 0, "identity is stable");

    // ... and it is the CONTENT's identity: flip the last byte of dense.bin, a fresh reader's identity must
    // differ; put the byte back and it must be the original again (the cache is per-instance, so each check
    // uses a fresh QfnSource).
    const fs::path dense = dir / "dense.bin";
    std::ifstream in(dense, std::ios::binary | std::ios::ate);
    const uint64_t last = (uint64_t) in.tellg() - 1;
    uint8_t orig = 0;
    in.seekg((std::streamoff) last);
    check((bool) in.read(reinterpret_cast<char*>(&orig), 1), "read the last byte of dense.bin");
    in.close();
    {
        // in|out, NOT ios::out alone: ofstream's default truncates on open, which would zero the file
        std::fstream f(dense, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp((std::streamoff) last);
        f.put((char) (orig == 0xff ? 0x00 : (uint8_t) (orig + 1)));
    }
    auto mutated = QfnSource::create(dir, err);
    check(mutated != nullptr, "the mutated pack still opens");
    if (mutated) {
        uint64_t id3 = 0;
        check(mutated->identity(id3, err), "identity of the mutated pack");
        check(id3 != id1, "identity changes when a pack byte changes");
    }
    {
        std::fstream f(dense, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp((std::streamoff) last);
        f.put((char) orig);
    }
    auto restored = QfnSource::create(dir, err);
    check(restored != nullptr, "the restored pack opens");
    if (restored) {
        uint64_t id4 = 0;
        check(restored->identity(id4, err), "identity of the restored pack");
        check(id4 == id1, "identity returns to the original when the byte is put back");
    }
}

// ---- open() routes a pack folder to QfnSource ------------------------------------------------------

void test_open(const fs::path& dir) {
    std::fprintf(stderr, "open():\n");
    std::string err;
    auto src = open(dir, err);
    check(src != nullptr, "open() reads a QFN pack folder");
    check(src && std::strcmp(src->kind(), "qfn-pack") == 0, "open() gives a QfnSource");
    // and it lists what the folder holds
    check(src && src->tensors().size() == (size_t) kNumTensors, "the opened source lists the tensors");
}

// ---- the refusals the engine's loader also makes ---------------------------------------------------

void write_index(const fs::path& dir, const std::string& text) {
    std::ofstream f(dir / "index.txt", std::ios::trunc);
    f << text;
}

void test_errors(const fs::path& dir) {
    std::fprintf(stderr, "refusals:\n");
    const fs::path sub = dir / "bad";
    fs::create_directories(sub);

    // no index.txt at all
    std::string err;
    check(QfnSource::create(dir / "nonexistent", err) == nullptr, "a missing folder refuses");
    check(!err.empty(), "the missing-folder refusal has a message");

    // an index with no header or no rows
    fs::create_directories(sub / "noheader");
    {
        std::ofstream f(sub / "noheader" / "index.txt");
        f << "blk.0.a.weight 0 2 0 16 0 16 2 2 0 0 0 0 0 0 0 0 0 0\n";
    }
    check(QfnSource::create(sub / "noheader", err) == nullptr, "an index with no header refuses");
    check(err.find("no header or no rows") != std::string::npos, "the no-header refusal says why");

    // a row that does not parse (18 of 19 fields)
    fs::create_directories(sub / "shortrow");
    write_index(sub / "shortrow",
                "# align 64 pool 64 tensors 1\n"
                "blk.0.a.weight 0 2 0 16 0 16 2 2 0 0 0 0 0 0 0 0 0\n");
    check(QfnSource::create(sub / "shortrow", err) == nullptr, "a short row refuses");
    check(err.find("could not parse a row") != std::string::npos, "the short-row refusal says why");

    // a file id that is not a pack file
    fs::create_directories(sub / "badfile");
    write_index(sub / "badfile",
                "# align 64 pool 64 tensors 1\n"
                "blk.0.a.weight 9 2 0 16 0 16 2 2 0 0 0 0 0 0 0 0 0 0\n");
    check(QfnSource::create(sub / "badfile", err) == nullptr, "an unknown file id refuses");
    check(err.find("not a pack file") != std::string::npos, "the unknown-file refusal says why");

    // open() on a directory with no index.txt refuses, and says it is not a QFN pack folder
    fs::create_directories(sub / "noidx");
    check(open(sub / "noidx", err) == nullptr, "open() refuses a folder with no index.txt");
    check(err.find("not a QFN pack folder") != std::string::npos, "the no-index refusal says why");
}

// ---- the refusal differences from the engine's loader (branch review N3; int-p8a review N5) -------------
//
// (a) and (b) are disclosed in the branch's report; this test pins each side so the timing cannot drift
// unnoticed, and (c) pins the shape-only refusal the int-p8a review found diverged:
// (a) a shape-only row (code_bits != 0 && dst_bytes == 0 - the pack carries the shape only): the engine
//     refuses the whole pack at load (weights.cpp's "only in its GGUF form"), QfnSource lists the row and
//     refuses the read - the read-refusal path this fixture set never exercised before;
// (b) a missing payload file: the engine fails at load ("cannot open"), QfnSource::create succeeds and the
//     failure is lazy - on the first read/map/identity.
// (c) a shape-only row that still carries src bytes: the engine refuses it at load like (a), and QfnSource
//     refuses the read and the map too - before int-p8a's fix it listed the row and served its src bytes.

void test_refusal_timing(const fs::path& dir) {
    std::fprintf(stderr, "refusal timing (the engine's load vs QfnSource's read):\n");
    const fs::path sub = dir / "timing";
    fs::create_directories(sub);
    std::string err;

    // (a) shape-only row: the engine refuses the pack at load, QfnSource lists + refuses the read
    {
        const fs::path p = sub / "shapeonly";
        fs::create_directories(p);
        write_index(p,
                    "# align 64 pool 64 tensors 1\n"
                    "blk.0.attn_q.weight 0 2 0 0 0 0 4 2 4 0 0 0 0 0 0 0 0 0\n");
        void* arena = nullptr;
        check(cudaMalloc(&arena, 64) == cudaSuccess, "timing arena allocated");
        strata::core::WeightTable wt;
        check(!wt.load(p.string(), arena, 64, err), "the engine refuses a shape-only row at load");
        check(err.find("only in its GGUF form") != std::string::npos, "the engine's load refusal says why");
        cudaFree(arena);
        auto src = QfnSource::create(p, err);
        check(src != nullptr, "QfnSource creates a pack with a shape-only row");
        if (src) {
            check(src->tensors().size() == 1, "the shape-only row is listed");
            const TensorRef* r = src->find("blk.0.attn_q.weight");
            check(r != nullptr && r->bytes == 0, "the listed row carries no bytes");
            std::vector<uint8_t> tmp(8);
            check(!src->read(*r, 0, tmp.data(), tmp.size()), "reading the shape-only row refuses");
            check(src->error().find("shape-only") != std::string::npos, "the read refusal says it is shape-only");
            MappedView mv;
            check(!src->map(*r, mv), "mapping the shape-only row refuses too");
        }
    }

    // (c) shape-only row with src bytes: the engine refuses the pack at load, QfnSource refuses the read too
    {
        const fs::path p = sub / "shapeonly_src";
        fs::create_directories(p);
        write_index(p,
                    "# align 64 pool 64 tensors 1\n"
                    "blk.0.attn_q.weight 0 2 0 16 0 0 4 2 4 0 0 0 0 0 0 0 0 0\n");
        void* arena = nullptr;
        check(cudaMalloc(&arena, 64) == cudaSuccess, "timing arena allocated (shape-only with src bytes)");
        strata::core::WeightTable wt;
        check(!wt.load(p.string(), arena, 64, err), "the engine refuses a shape-only row with src bytes at load");
        check(err.find("only in its GGUF form") != std::string::npos, "the engine's load refusal says why");
        cudaFree(arena);
        auto src = QfnSource::create(p, err);
        check(src != nullptr, "QfnSource creates a pack with a shape-only row carrying src bytes");
        if (src) {
            check(src->tensors().size() == 1, "the shape-only row is listed");
            const TensorRef* r = src->find("blk.0.attn_q.weight");
            check(r != nullptr && r->bytes == 16, "the listed row carries its src bytes");
            std::vector<uint8_t> tmp(8);
            check(!src->read(*r, 0, tmp.data(), tmp.size()), "reading the shape-only row refuses");
            check(src->error().find("shape-only") != std::string::npos, "the read refusal says it is shape-only");
            MappedView mv;
            check(!src->map(*r, mv), "mapping the shape-only row refuses too");
        }
    }

    // (b) missing payload file: the engine fails at load, QfnSource fails lazily
    {
        const fs::path p = sub / "missing";
        fs::create_directories(p);
        write_index(p,
                    "# align 64 pool 64 tensors 1\n"
                    "blk.0.attn_q.weight 0 2 0 16 0 16 4 4 0 0 0 0 0 0 0 0 0 0\n");
        void* arena = nullptr;
        check(cudaMalloc(&arena, 64) == cudaSuccess, "timing arena allocated (missing file)");
        strata::core::WeightTable wt;
        check(!wt.load(p.string(), arena, 64, err), "the engine fails at load on a missing payload file");
        check(err.find("cannot open") != std::string::npos, "the engine's load failure says it cannot open the file");
        cudaFree(arena);
        auto src = QfnSource::create(p, err);
        check(src != nullptr, "QfnSource creates a pack whose payload file is missing");
        if (src) {
            check(src->tensors().size() == 1, "the row is listed without the file being opened");
            const TensorRef* r = src->find("blk.0.attn_q.weight");
            std::vector<uint8_t> tmp(8);
            check(!src->read(*r, 0, tmp.data(), tmp.size()), "the first read refuses");
            check(src->error().find("cannot open") != std::string::npos,
                  "the lazy read failure says it cannot open the file");
            MappedView mv;
            check(!src->map(*r, mv), "map refuses too");
            uint64_t id = 0;
            check(!src->identity(id, err), "identity refuses (a missing file is an error)");
            check(err.find("cannot open") != std::string::npos, "the identity failure says it cannot open the file");
        }
    }
}

}  // namespace

int main() {
    maya::gpu::fake::configure(maya::gpu::fake::Config{});   // the fake's shape: VRAM + host RAM per node
    try {
        TempDir dir;
        write_pack(dir.path);
        test_parity(dir.path);
        test_qfn_source(dir.path);
        test_open(dir.path);
        test_errors(dir.path);
        test_refusal_timing(dir.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "artifact qfn_source_test threw: %s\n", e.what());
        return 1;
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "artifact qfn_source_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("artifact qfn_source_test: %d checks OK\n", g_checks);
    return 0;
}